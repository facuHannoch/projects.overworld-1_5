import os
import queue
import shutil
import sys
import threading
import time
import traceback
from dataclasses import dataclass

import numpy as np
import torch
from diffusers.modular_pipelines import ModularPipeline
from diffusers.utils import load_image

try:
    import pygame
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing `pygame`.\n"
        "Install it in the venv you use for this script:\n"
        "  uv pip install pygame\n"
    ) from exc


MODEL_ID = os.getenv("MODEL_ID", "Overworld/Waypoint-1.5-1B")
PROMPT = os.getenv("PROMPT", "An explorable world")
DISPLAY_SCALE = float(os.getenv("DISPLAY_SCALE", "0.75"))
TARGET_FPS = int(os.getenv("TARGET_FPS", "60"))
QUEUE_FRAMES = int(os.getenv("QUEUE_FRAMES", "4"))
MOUSE_SENSITIVITY = float(os.getenv("MOUSE_SENSITIVITY", "0.05"))
MOUSE_CLAMP = float(os.getenv("MOUSE_CLAMP", "2.0"))
COMPILE_MODE = os.getenv("COMPILE_MODE", "reduce-overhead")
DISABLE_CUDAGRAPHS = os.getenv("DISABLE_CUDAGRAPHS", "1") != "0"
SEED_IMAGE = os.getenv(
    "SEED_IMAGE",
    "https://huggingface.co/spaces/Overworld/waypoint-1-small/resolve/main/starter_18.png",
)


@dataclass
class ControlState:
    buttons: set[int]
    mouse: list[float]


def maybe_disable_cudagraphs() -> None:
    if not DISABLE_CUDAGRAPHS:
        return

    try:
        import torch._inductor.config as inductor_config

        inductor_config.triton.cudagraphs = False
        print("Disabled TorchInductor CUDA graphs for threaded generation.", flush=True)
    except Exception as exc:
        print(f"Could not disable CUDA graphs: {exc}", flush=True)


def frame_to_surface(frame: np.ndarray) -> pygame.Surface:
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return pygame.surfarray.make_surface(np.swapaxes(frame, 0, 1))


def put_latest(frame_queue: queue.Queue, frame: np.ndarray) -> None:
    while True:
        try:
            frame_queue.put_nowait(frame)
            return
        except queue.Full:
            try:
                frame_queue.get_nowait()
            except queue.Empty:
                return


def load_pipeline() -> ModularPipeline:
    started = time.monotonic()
    print(f"Loading pipeline: {MODEL_ID}", flush=True)
    pipe = ModularPipeline.from_pretrained(MODEL_ID, trust_remote_code=True)

    print("Loading components onto GPU...", flush=True)
    pipe.load_components(
        device_map="cuda",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    print("Applying inference patches...", flush=True)
    pipe.transformer.apply_inference_patches()
    if shutil.which("cc") or shutil.which("gcc"):
        print(f"Compiling transformer with mode={COMPILE_MODE}...", flush=True)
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

    print(f"Loaded pipeline in {time.monotonic() - started:.2f}s", flush=True)
    return pipe


def configured_image_size(pipe: ModularPipeline) -> tuple[int, int]:
    patch_h, patch_w = pipe.config.patch
    image_width = pipe.config.width * patch_w * pipe.config.vae_scale_factor
    image_height = pipe.config.height * patch_h * pipe.config.vae_scale_factor
    return image_width, image_height


def seed_world(pipe: ModularPipeline):
    width, height = configured_image_size(pipe)
    started = time.monotonic()
    print(f"Loading seed image at {width}x{height}", flush=True)
    image = load_image(SEED_IMAGE).resize((width, height))

    print("Generating initial state...", flush=True)
    state = pipe(
        image=image,
        prompt=PROMPT,
        button=set(),
        mouse=(0.0, 0.0),
        output_type="pil",
    )
    state.values["image"] = None

    images = state.values.get("images") or [image]
    first_frame = np.asarray(images[-1].convert("RGB"), dtype=np.uint8)
    torch.cuda.empty_cache()
    print(f"Seeded world in {time.monotonic() - started:.2f}s", flush=True)
    return state, first_frame


def update_controls_from_pygame(control: ControlState) -> None:
    keys = pygame.key.get_pressed()
    buttons = set()

    if keys[pygame.K_w]:
        buttons.add(87)
    if keys[pygame.K_a]:
        buttons.add(65)
    if keys[pygame.K_s]:
        buttons.add(83)
    if keys[pygame.K_d]:
        buttons.add(68)
    if keys[pygame.K_SPACE]:
        buttons.add(32)
    if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]:
        buttons.add(16)
    if pygame.mouse.get_pressed(3)[0]:
        buttons.add(1)
    if pygame.mouse.get_pressed(3)[2]:
        buttons.add(2)

    dx, dy = pygame.mouse.get_rel()
    control.buttons = buttons
    control.mouse[0] = float(np.clip(dx * MOUSE_SENSITIVITY, -MOUSE_CLAMP, MOUSE_CLAMP))
    control.mouse[1] = float(np.clip(dy * MOUSE_SENSITIVITY, -MOUSE_CLAMP, MOUSE_CLAMP))


def generation_worker(
    pipe: ModularPipeline,
    state,
    control: ControlState,
    control_lock: threading.Lock,
    frame_queue: queue.Queue,
    stop_event: threading.Event,
) -> None:
    frame_count = 0
    while not stop_event.is_set():
        with control_lock:
            buttons = set(control.buttons)
            mouse = tuple(control.mouse)

        try:
            started = time.monotonic()
            print(f"Generating frame... buttons={sorted(buttons)} mouse={mouse}", flush=True)
            state = pipe(
                state,
                button=buttons,
                mouse=mouse,
                output_type="pil",
            )
        except Exception as exc:
            print("Generation failed:", file=sys.stderr, flush=True)
            traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
            stop_event.set()
            return

        images = state.values.get("images") or []
        frame_count += len(images)
        elapsed = time.monotonic() - started
        print(f"Generated {len(images)} image(s), total={frame_count}, elapsed={elapsed:.2f}s", flush=True)
        for image in images:
            put_latest(frame_queue, np.asarray(image.convert("RGB"), dtype=np.uint8))


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA is not available to PyTorch.", file=sys.stderr)
        return 1

    maybe_disable_cudagraphs()
    pipe = load_pipeline()
    state, seed_frame = seed_world(pipe)

    height, width = seed_frame.shape[:2]
    window_size = (int(width * DISPLAY_SCALE), int(height * DISPLAY_SCALE))

    frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=QUEUE_FRAMES)
    put_latest(frame_queue, seed_frame)

    pygame.init()
    screen = pygame.display.set_mode(window_size)
    pygame.display.set_caption("Waypoint 1.5 720p Interactive")
    clock = pygame.time.Clock()
    pygame.mouse.get_rel()

    control = ControlState(buttons=set(), mouse=[0.0, 0.0])
    control_lock = threading.Lock()
    stop_event = threading.Event()
    worker = threading.Thread(
        target=generation_worker,
        args=(pipe, state, control, control_lock, frame_queue, stop_event),
        daemon=True,
    )
    worker.start()

    last_frame = seed_frame
    running = True
    last_status = time.monotonic()

    print("Controls: W/A/S/D move, mouse look, left/right click, Space, Shift. Esc or close window quits.")
    while running and not stop_event.is_set():
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        with control_lock:
            update_controls_from_pygame(control)

        try:
            last_frame = frame_queue.get_nowait()
        except queue.Empty:
            pass

        surface = frame_to_surface(last_frame)
        if surface.get_size() != window_size:
            surface = pygame.transform.scale(surface, window_size)
        screen.blit(surface, (0, 0))
        pygame.display.flip()

        now = time.monotonic()
        if now - last_status > 2:
            pygame.display.set_caption(
                f"Waypoint 1.5 720p Interactive | queued frames: {frame_queue.qsize()}"
            )
            last_status = now

        clock.tick(TARGET_FPS)

    stop_event.set()
    worker.join(timeout=2)
    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
