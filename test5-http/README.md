# Test5 HTTP/WebSocket Remote Interactive

This prototype splits the 720p Diffusers pipeline into:

- `server.py`: FastAPI WebSocket server that loads the model, owns the world state/KV cache, receives controls, and streams JPEG frames.
- `client.py`: pygame client that captures keyboard/mouse input, sends controls over WebSocket, and displays returned frames.

## Install

On the GPU server:

```bash
uv pip install -r requirements.txt
```

On the client machine:

```bash
uv pip install pygame websocket-client pillow numpy
```

If the client is the same machine/venv, `requirements.txt` is enough.

## Run Server

From this directory:

```bash
cd test5-http
python server.py
```

Or from the repo root:

```bash
python test5-http/server.py
```

Useful server env vars:

```bash
MODEL_ID=Overworld/Waypoint-1.5-1B
PORT=8000
HOST=0.0.0.0
JPEG_QUALITY=80
DISABLE_CUDAGRAPHS=1
SEED_IMAGE=/path/to/image.png
```

## Run Client

On the client machine:

```bash
WS_URL=ws://SERVER_IP:8000/ws python test5-http/client.py
```

Useful client env vars:

```bash
SEND_HZ=8
QUEUE_FRAMES=8
MOUSE_SENSITIVITY=0.05
MOUSE_CLAMP=2.0
DISPLAY_SCALE=0.75
GRAB_MOUSE=1
```

Controls:

```text
W/A/S/D   movement
Mouse     look
Click     button 1 / 2
Space     button 32
Shift     button 16
Esc       quit
```

