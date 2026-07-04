import os
import queue
import sys
import threading
import time
import traceback
from dataclasses import dataclass
import inspect

import numpy as np
import torch
from diffusers.utils import load_image

try:
    import torch._inductor.config as inductor_config

    inductor_config.triton.cudagraphs = False
except Exception:
    pass

try:
    import pygame
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing `pygame`.\n"
        "Install it in the venv you use for this script:\n"
        "  uv pip install pygame\n"
    ) from exc

try:
    from world_engine import CtrlInput, WorldEngine
    import world_engine.world_engine as world_engine_module
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing `world_engine`.\n"
        "Install it in this venv with:\n"
        '  uv pip install --upgrade --ignore-installed "world_engine @ git+https://github.com/Overworldai/world_engine.git"\n'
    ) from exc

if hasattr(world_engine_module, "COMPILE_OPTIONS"):
    world_engine_module.COMPILE_OPTIONS["triton.cudagraphs"] = False
    compile_options = dict(world_engine_module.COMPILE_OPTIONS)
    denoise_fn = getattr(WorldEngine._denoise_pass, "__wrapped__", WorldEngine._denoise_pass)
    cache_fn = getattr(WorldEngine._cache_pass, "__wrapped__", WorldEngine._cache_pass)
    WorldEngine._denoise_pass = torch.compile(
        fullgraph=True, dynamic=False, options=compile_options
    )(denoise_fn)
    WorldEngine._cache_pass = torch.compile(
        fullgraph=True, dynamic=False, options=compile_options
    )(cache_fn)


MODEL_ID = os.getenv("MODEL_ID", "Overworld/Waypoint-1.5-1B-360P")
PROMPT = os.getenv("PROMPT", "")
WIDTH = int(os.getenv("WIDTH", "640"))
HEIGHT = int(os.getenv("HEIGHT", "360"))
DISPLAY_SCALE = float(os.getenv("DISPLAY_SCALE", "1"))
TARGET_FPS = int(os.getenv("TARGET_FPS", "60"))
DEVICE = os.getenv("DEVICE", "cuda")
QUANT = os.getenv("QUANT") or None
QUEUE_FRAMES = int(os.getenv("QUEUE_FRAMES", "8"))
MOUSE_SENSITIVITY = float(os.getenv("MOUSE_SENSITIVITY", "0.025"))
FRAME_STRIDE = int(os.getenv("FRAME_STRIDE", "2"))
SEED_IMAGE = os.getenv(
    "SEED_IMAGE",
    "https://huggingface.co/spaces/Overworld/waypoint-1-small/resolve/main/starter_18.png",
)

CTRL_INPUT_PARAMS = set(inspect.signature(CtrlInput).parameters)


@dataclass
class ControlState:
    buttons: set[int]
    mouse: list[float]
    scroll: int


def load_seed_batch() -> torch.Tensor:
    image = load_image(SEED_IMAGE).resize((WIDTH, HEIGHT))
    frame = np.asarray(image.convert("RGB"), dtype=np.uint8)
    frames = np.repeat(frame[None], 4, axis=0)
    return torch.from_numpy(frames)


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


def make_ctrl(control: ControlState) -> CtrlInput:
    kwargs = {
        "button": set(control.buttons),
        "mouse": list(control.mouse),
    }
    if "scroll" in CTRL_INPUT_PARAMS:
        kwargs["scroll"] = control.scroll
    return CtrlInput(**kwargs)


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
    control.mouse[0] = float(np.clip(dx * MOUSE_SENSITIVITY, -1.0, 1.0))
    control.mouse[1] = float(np.clip(dy * MOUSE_SENSITIVITY, -1.0, 1.0))


def maybe_set_prompt(engine: WorldEngine) -> None:
    if not PROMPT:
        return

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


def generation_worker(
    engine: WorldEngine,
    control: ControlState,
    control_lock: threading.Lock,
    frame_queue: queue.Queue,
    stop_event: threading.Event,
) -> None:
    step = 0
    while not stop_event.is_set():
        with control_lock:
            ctrl = make_ctrl(control)

        try:
            started = time.monotonic()
            print("Generating chunk...", flush=True)
            generated = engine.gen_frame(ctrl=ctrl).detach().cpu().numpy()
        except Exception as exc:
            print("Generation failed:", file=sys.stderr, flush=True)
            traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
            stop_event.set()
            return

        step += 1
        elapsed = time.monotonic() - started
        print(f"Generated chunk {step} ({len(generated)} frames) in {elapsed:.2f}s", flush=True)
        for frame in generated[::FRAME_STRIDE]:
            put_latest(frame_queue, frame)


def main() -> int:
    if not torch.cuda.is_available() and DEVICE.startswith("cuda"):
        print("CUDA is not available to PyTorch.", file=sys.stderr)
        return 1

    started = time.monotonic()
    print(f"Loading WorldEngine: {MODEL_ID}", flush=True)
    engine = WorldEngine(MODEL_ID, quant=QUANT, device=DEVICE)
    print(f"Loaded WorldEngine in {time.monotonic() - started:.2f}s", flush=True)
    maybe_set_prompt(engine)

    started = time.monotonic()
    print(f"Loading seed image at {WIDTH}x{HEIGHT}", flush=True)
    seed_frames = load_seed_batch()
    engine.append_frame(seed_frames)
    print(f"Seeded world in {time.monotonic() - started:.2f}s", flush=True)

    frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=QUEUE_FRAMES)
    for frame in seed_frames.numpy():
        put_latest(frame_queue, frame)

    pygame.init()
    window_size = (int(WIDTH * DISPLAY_SCALE), int(HEIGHT * DISPLAY_SCALE))
    screen = pygame.display.set_mode(window_size)
    pygame.display.set_caption("Waypoint 1.5 360p Interactive")
    clock = pygame.time.Clock()
    pygame.mouse.get_rel()

    control = ControlState(buttons=set(), mouse=[0.0, 0.0], scroll=0)
    control_lock = threading.Lock()
    stop_event = threading.Event()
    worker = threading.Thread(
        target=generation_worker,
        args=(engine, control, control_lock, frame_queue, stop_event),
        daemon=True,
    )
    worker.start()

    last_frame = seed_frames[-1].numpy()
    last_status = time.monotonic()
    running = True

    print("Controls: W/A/S/D move, mouse look, left/right click, Space, Shift. Esc or close window quits.")
    while running and not stop_event.is_set():
        scroll = 0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif event.type == pygame.MOUSEWHEEL:
                scroll += int(np.sign(event.y))

        with control_lock:
            update_controls_from_pygame(control)
            control.scroll = scroll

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
                f"Waypoint 1.5 360p Interactive | queued frames: {frame_queue.qsize()}"
            )
            last_status = now

        clock.tick(TARGET_FPS)

    stop_event.set()
    worker.join(timeout=2)
    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
