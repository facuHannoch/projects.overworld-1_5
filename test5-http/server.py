import asyncio
import base64
import io
import os
import shutil
import time
import traceback
from dataclasses import dataclass

import numpy as np
import torch
from diffusers.modular_pipelines import ModularPipeline
from diffusers.utils import load_image
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from PIL import Image


MODEL_ID = os.getenv("MODEL_ID", "Overworld/Waypoint-1.5-1B")
PROMPT = os.getenv("PROMPT", "An explorable world")
COMPILE_MODE = os.getenv("COMPILE_MODE", "reduce-overhead")
DISABLE_CUDAGRAPHS = os.getenv("DISABLE_CUDAGRAPHS", "1") != "0"
JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "80"))
SEED_IMAGE = os.getenv(
    "SEED_IMAGE",
    "https://huggingface.co/spaces/Overworld/waypoint-1-small/resolve/main/starter_18.png",
)

app = FastAPI()


@dataclass
class Control:
    buttons: set[int]
    mouse: tuple[float, float]


class WorldSession:
    def __init__(self):
        self.pipe: ModularPipeline | None = None
        self.state = None
        self.width = 0
        self.height = 0
        self._lock = asyncio.Lock()

    def load(self) -> None:
        if self.pipe is not None:
            return

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available to PyTorch on the server")

        if DISABLE_CUDAGRAPHS:
            try:
                import torch._inductor.config as inductor_config

                inductor_config.triton.cudagraphs = False
                print("Disabled TorchInductor CUDA graphs.", flush=True)
            except Exception as exc:
                print(f"Could not disable CUDA graphs: {exc}", flush=True)

        started = time.monotonic()
        print(f"Loading pipeline: {MODEL_ID}", flush=True)
        pipe = ModularPipeline.from_pretrained(MODEL_ID, trust_remote_code=True)
        pipe.load_components(
            device_map="cuda",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        pipe.transformer.apply_inference_patches()

        if shutil.which("cc") or shutil.which("gcc"):
            print("Compiling transformer...", flush=True)
            if DISABLE_CUDAGRAPHS:
                pipe.transformer.compile(
                    fullgraph=True,
                    dynamic=False,
                    options={"triton.cudagraphs": False},
                )
            else:
                pipe.transformer.compile(
                    fullgraph=True,
                    mode=COMPILE_MODE,
                    dynamic=False,
                )
        else:
            print("Skipping torch.compile because no C compiler was found.", flush=True)

        self.pipe = pipe
        self.width, self.height = self._configured_image_size()
        print(f"Loaded model in {time.monotonic() - started:.2f}s", flush=True)

    def seed(self, seed_image: str | None = None, prompt: str | None = None) -> list[Image.Image]:
        self.load()
        assert self.pipe is not None

        started = time.monotonic()
        image_source = seed_image or SEED_IMAGE
        prompt = prompt if prompt is not None else PROMPT
        print(f"Seeding world at {self.width}x{self.height}", flush=True)
        image = load_image(image_source).resize((self.width, self.height))
        self.state = self.pipe(
            image=image,
            prompt=prompt,
            button=set(),
            mouse=(0.0, 0.0),
            output_type="pil",
        )
        self.state.values["image"] = None
        torch.cuda.empty_cache()
        print(f"Seeded world in {time.monotonic() - started:.2f}s", flush=True)
        return self.state.values.get("images") or [image]

    def generate(self, control: Control) -> list[Image.Image]:
        self.load()
        if self.state is None:
            self.seed()
        assert self.pipe is not None

        started = time.monotonic()
        print(
            f"Generating: buttons={sorted(control.buttons)} mouse={control.mouse}",
            flush=True,
        )
        self.state = self.pipe(
            self.state,
            button=control.buttons,
            mouse=control.mouse,
            output_type="pil",
        )
        images = self.state.values.get("images") or []
        print(f"Generated {len(images)} frame(s) in {time.monotonic() - started:.2f}s", flush=True)
        return images

    def _configured_image_size(self) -> tuple[int, int]:
        assert self.pipe is not None
        patch_h, patch_w = self.pipe.config.patch
        width = self.pipe.config.width * patch_w * self.pipe.config.vae_scale_factor
        height = self.pipe.config.height * patch_h * self.pipe.config.vae_scale_factor
        return width, height


session = WorldSession()


def encode_frame(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def parse_control(payload: dict) -> Control:
    buttons = payload.get("buttons") or []
    mouse = payload.get("mouse") or [0.0, 0.0]
    return Control(
        buttons={int(button) for button in buttons},
        mouse=(float(mouse[0]), float(mouse[1])),
    )


@app.get("/health")
async def health():
    return {
        "ok": True,
        "model_id": MODEL_ID,
        "loaded": session.pipe is not None,
        "seeded": session.state is not None,
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    await websocket.send_json({"type": "hello", "model_id": MODEL_ID})

    try:
        while True:
            payload = await websocket.receive_json()
            msg_type = payload.get("type")

            if msg_type == "seed":
                async with session._lock:
                    images = await asyncio.to_thread(
                        session.seed,
                        payload.get("seed_image"),
                        payload.get("prompt"),
                    )
                await websocket.send_json(
                    {
                        "type": "seeded",
                        "width": session.width,
                        "height": session.height,
                        "frames": [encode_frame(image) for image in images],
                    }
                )
            elif msg_type == "control":
                control = parse_control(payload)
                async with session._lock:
                    images = await asyncio.to_thread(session.generate, control)
                for image in images:
                    await websocket.send_json(
                        {
                            "type": "frame",
                            "width": image.width,
                            "height": image.height,
                            "jpeg": encode_frame(image),
                        }
                    )
            elif msg_type == "reset":
                async with session._lock:
                    session.state = None
                    if session.pipe is not None:
                        torch.cuda.empty_cache()
                await websocket.send_json({"type": "reset"})
            else:
                await websocket.send_json(
                    {"type": "error", "message": f"Unknown message type: {msg_type}"}
                )
    except WebSocketDisconnect:
        print("WebSocket disconnected.", flush=True)
    except Exception as exc:
        traceback.print_exception(type(exc), exc, exc.__traceback__)
        await websocket.send_json({"type": "error", "message": str(exc)})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
