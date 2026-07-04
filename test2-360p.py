import os
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers.utils import load_image

try:
    from world_engine import CtrlInput, WorldEngine
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing `world_engine`.\n"
        "Install it with:\n"
        '  uv pip install --upgrade --ignore-installed "world_engine @ git+https://github.com/Overworldai/world_engine.git"\n'
    ) from exc


MODEL_ID = os.getenv("MODEL_ID", "Overworld/Waypoint-1.5-1B-360P")
PROMPT = os.getenv("PROMPT", "An explorable world")
OUTPUT = os.getenv("OUTPUT", "waypoint-360p.mp4")
NUM_STEPS = int(os.getenv("NUM_STEPS", "8"))
WIDTH = int(os.getenv("WIDTH", "640"))
HEIGHT = int(os.getenv("HEIGHT", "360"))
DEVICE = os.getenv("DEVICE", "cuda")
QUANT = os.getenv("QUANT") or None
SEED_IMAGE = os.getenv(
    "SEED_IMAGE",
    "https://huggingface.co/spaces/Overworld/waypoint-1-small/resolve/main/starter_18.png",
)


KEY_TO_BUTTON = {
    "w": 87,
    "a": 65,
    "s": 83,
    "d": 68,
    "space": 32,
}


def load_seed_batch() -> torch.Tensor:
    image = load_image(SEED_IMAGE).resize((WIDTH, HEIGHT))
    frame = np.asarray(image.convert("RGB"), dtype=np.uint8)
    frames = np.repeat(frame[None], 4, axis=0)
    return torch.from_numpy(frames)


def parse_ctrl(command: str) -> CtrlInput:
    buttons = set()
    mouse = [0.0, 0.0]

    for token in command.lower().replace("+", " ").split():
        if token in KEY_TO_BUTTON:
            buttons.add(KEY_TO_BUTTON[token])
        elif token == "left":
            mouse[0] -= 0.2
        elif token == "right":
            mouse[0] += 0.2
        elif token == "up":
            mouse[1] -= 0.2
        elif token == "down":
            mouse[1] += 0.2

    return CtrlInput(button=buttons, mouse=mouse)


def scripted_controls() -> list[CtrlInput]:
    return (
        [CtrlInput(button={87})] * 4
        + [CtrlInput(button={65})] * 2
        + [CtrlInput(button={68})] * 2
    )


def export_video(frames: list[np.ndarray], output_path: Path, fps: int = 60) -> None:
    try:
        import imageio.v3 as iio
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing video export dependency.\n"
            "Install it in this venv with:\n"
            "  uv pip install imageio imageio-ffmpeg\n"
        ) from exc

    iio.imwrite(output_path, np.asarray(frames), fps=fps)


def main() -> int:
    if not torch.cuda.is_available() and DEVICE.startswith("cuda"):
        print("CUDA is not available to PyTorch.", file=sys.stderr)
        return 1

    print(f"Loading WorldEngine: {MODEL_ID}", flush=True)
    engine = WorldEngine(MODEL_ID, quant=QUANT, device=DEVICE)

    if PROMPT:
        print(f"Setting prompt: {PROMPT}", flush=True)
        try:
            engine.set_prompt(PROMPT)
        except RuntimeError as exc:
            if "prompt_encoder is not initialized" not in str(exc):
                raise
            print(
                "This checkpoint has no initialized prompt encoder; continuing without prompt conditioning.",
                flush=True,
            )

    print(f"Loading seed image at {WIDTH}x{HEIGHT}", flush=True)
    seed_frames = load_seed_batch()
    engine.append_frame(seed_frames)

    frames = [frame for frame in seed_frames.numpy()]

    interactive = sys.stdin.isatty() and os.getenv("SCRIPTED", "0") != "1"
    if interactive:
        print("Controls: w/a/s/d, space, left/right/up/down. Empty input = no-op. q = quit.")
        step = 0
        while step < NUM_STEPS:
            command = input(f"step {step + 1}/{NUM_STEPS}> ").strip()
            if command.lower() in {"q", "quit", "exit"}:
                break
            ctrl = parse_ctrl(command)
            print("Generating 4 frames...", flush=True)
            generated = engine.gen_frame(ctrl=ctrl).detach().cpu().numpy()
            frames.extend(generated)
            step += 1
    else:
        controls = scripted_controls()
        for step in range(NUM_STEPS):
            ctrl = controls[step % len(controls)]
            print(f"Generating step {step + 1}/{NUM_STEPS}", flush=True)
            generated = engine.gen_frame(ctrl=ctrl).detach().cpu().numpy()
            frames.extend(generated)

    output_path = Path(OUTPUT)
    print(f"Exporting {len(frames)} frames to {output_path}", flush=True)
    export_video(frames, output_path, fps=60)
    print(f"Wrote {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
