import base64
import io
import json
import os
import queue
import threading
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

try:
    import pygame
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing `pygame`.\n"
        "Install it locally with:\n"
        "  uv pip install pygame\n"
    ) from exc

try:
    import websocket
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing `websocket-client`.\n"
        "Install it locally with:\n"
        "  uv pip install websocket-client\n"
    ) from exc


WS_URL = os.getenv("WS_URL", "ws://127.0.0.1:8000/ws")
PROMPT = os.getenv("PROMPT", "An explorable world")
SEED_IMAGE = os.getenv("SEED_IMAGE")
DISPLAY_SCALE = float(os.getenv("DISPLAY_SCALE", "0.75"))
TARGET_FPS = int(os.getenv("TARGET_FPS", "60"))
SEND_HZ = float(os.getenv("SEND_HZ", "8"))
QUEUE_FRAMES = int(os.getenv("QUEUE_FRAMES", "8"))
MOUSE_SENSITIVITY = float(os.getenv("MOUSE_SENSITIVITY", "0.05"))
MOUSE_CLAMP = float(os.getenv("MOUSE_CLAMP", "2.0"))
GRAB_MOUSE = os.getenv("GRAB_MOUSE", "1") != "0"


@dataclass
class ControlState:
    buttons: set[int]
    mouse: list[float]


def frame_to_surface(frame: np.ndarray) -> pygame.Surface:
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return pygame.surfarray.make_surface(np.swapaxes(frame, 0, 1))


def decode_frame(jpeg_b64: str) -> np.ndarray:
    data = base64.b64decode(jpeg_b64)
    image = Image.open(io.BytesIO(data)).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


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


def update_controls(control: ControlState) -> None:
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


def receiver(ws: websocket.WebSocket, frame_queue: queue.Queue, stop_event: threading.Event) -> None:
    while not stop_event.is_set():
        try:
            raw = ws.recv()
            if not raw:
                stop_event.set()
                return
            payload = json.loads(raw)
        except Exception as exc:
            print(f"Receiver stopped: {exc}", flush=True)
            stop_event.set()
            return

        msg_type = payload.get("type")
        if msg_type in {"frame", "seeded"}:
            frames = payload.get("frames")
            if frames is None:
                frames = [payload["jpeg"]]
            for frame_b64 in frames:
                put_latest(frame_queue, decode_frame(frame_b64))
        elif msg_type == "hello":
            print(f"Connected to model: {payload.get('model_id')}", flush=True)
        elif msg_type == "error":
            print(f"Server error: {payload.get('message')}", flush=True)
        else:
            print(f"Server message: {payload}", flush=True)


def send_seed(ws: websocket.WebSocket) -> None:
    payload = {"type": "seed", "prompt": PROMPT}
    if SEED_IMAGE:
        payload["seed_image"] = SEED_IMAGE
    print("Requesting server seed...", flush=True)
    ws.send(json.dumps(payload))


def main() -> int:
    print(f"Connecting to {WS_URL}", flush=True)
    ws = websocket.create_connection(WS_URL)

    pygame.init()
    screen = pygame.display.set_mode((960, 540), pygame.RESIZABLE)
    pygame.display.set_caption("Waypoint Remote Client")
    clock = pygame.time.Clock()
    pygame.mouse.get_rel()
    if GRAB_MOUSE:
        pygame.event.set_grab(True)
        pygame.mouse.set_visible(False)

    frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=QUEUE_FRAMES)
    stop_event = threading.Event()
    receiver_thread = threading.Thread(
        target=receiver,
        args=(ws, frame_queue, stop_event),
        daemon=True,
    )
    receiver_thread.start()
    send_seed(ws)

    control = ControlState(buttons=set(), mouse=[0.0, 0.0])
    last_frame = np.zeros((540, 960, 3), dtype=np.uint8)
    last_send = 0.0
    running = True

    print("Controls: W/A/S/D move, mouse look, left/right click, Space, Shift. Esc quits.")
    while running and not stop_event.is_set():
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        update_controls(control)

        now = time.monotonic()
        if now - last_send >= 1.0 / SEND_HZ:
            ws.send(
                json.dumps(
                    {
                        "type": "control",
                        "buttons": sorted(control.buttons),
                        "mouse": control.mouse,
                    }
                )
            )
            last_send = now

        try:
            last_frame = frame_queue.get_nowait()
        except queue.Empty:
            pass

        surface = frame_to_surface(last_frame)
        window_size = screen.get_size()
        if surface.get_size() != window_size:
            surface = pygame.transform.scale(surface, window_size)
        screen.blit(surface, (0, 0))
        pygame.display.flip()
        pygame.display.set_caption(f"Waypoint Remote Client | queued frames: {frame_queue.qsize()}")
        clock.tick(TARGET_FPS)

    stop_event.set()
    try:
        ws.close()
    except Exception:
        pass
    if GRAB_MOUSE:
        pygame.event.set_grab(False)
        pygame.mouse.set_visible(True)
    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
