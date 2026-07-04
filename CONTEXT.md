# Project Context: Overworld Waypoint 1.5 Experiments

This document summarizes the conversation, experiments, code changes, model/runtime learnings, and current state of the repository. It is intended both as a human-readable project log and as a handoff document for a future AI agent starting a new session.

## Repository

Working directory:

```text
/home/fuser/files/overworld-1_5
```

Important files currently present:

```text
test1.py
test2-360p.py
test3-interactive.py
test4-720p-interactive.py
test5-http/server.py
test5-http/client.py
test5-http/README.md
architecture.md
CONTEXT.md
requirements.txt
requirements-venv2.txt
test5-http/requirements.txt
cudatest.py
things.md
waypoint-v1-5.mp4
waypoint-360p.mp4
```

There are two practical runtime tracks:

1. **720p-ish Diffusers ModularPipeline path**
   - Uses `Overworld/Waypoint-1.5-1B`.
   - Loaded with `diffusers.modular_pipelines.ModularPipeline`.
   - Main scripts: `test1.py`, `test4-720p-interactive.py`, `test5-http/server.py`.

2. **360p world_engine path**
   - Uses `Overworld/Waypoint-1.5-1B-360P`.
   - This checkpoint is not a Diffusers ModularPipeline repo. It only has `config.yaml` and `model.safetensors`.
   - Loaded with the official `world_engine` runtime from `https://github.com/Overworldai/world_engine`.
   - Main scripts: `test2-360p.py`, `test3-interactive.py`.

## Environment Background

The user is on Windows with WSL and an NVIDIA GPU. CUDA is accessible in the user's real WSL shell. The project evolved through multiple Python environments:

- Initial `.venv` used Python 3.14, which caused compatibility problems with ML packages and wheels.
- The project was moved to Python 3.12 for better PyTorch/FlashInfer/world_engine compatibility.
- A separate `.venv2` was created for the 360p `world_engine` runtime.

Important CUDA/PyTorch observations:

- `nvidia-smi` and CUDA may work in the user's WSL shell even if the managed sandbox cannot see the GPU.
- The current interactive 720p work assumes PyTorch with CUDA 12.6-class wheels.
- `cudatest.py` was used to verify:

```text
torch 2.12.1+cu126
torch.cuda.is_available() == True
torch.version.cuda == 12.6
BlockMask.from_kv_blocks signature includes compute_q_blocks
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
```

The `compute_q_blocks` argument mattered because earlier `torch 2.6.0+cu124` was too old for the model code.

## Dependency Lessons

Initial `requirements.txt` was too minimal:

```text
diffusers
torch
transformers
tensordict
```

Packages added while debugging:

```text
accelerate
einops
ftfy
imageio
imageio-ffmpeg
pygame
fastapi
uvicorn[standard]
websocket-client
```

Current top-level `requirements.txt`:

```text
--extra-index-url https://download.pytorch.org/whl/cu126

torch>=2.7
torchaudio
torchvision
diffusers
transformers
tensordict
accelerate
einops
ftfy

imageio
imageio-ffmpeg
pygame
fastapi
uvicorn[standard]
websocket-client

world_engine @ git+https://github.com/Overworldai/world_engine.git
```

Current `requirements-venv2.txt`:

```text
imageio
imageio-ffmpeg
pygame
world_engine @git+https://github.com/Overworldai/world_engine.git
```

Current `test5-http/requirements.txt` mirrors the top-level remote-server dependencies.

## Early `test1.py` Fixes

The original `test1.py` had two core bugs:

1. It appended lists of images into `frames`, creating a nested list.
2. It exported an undefined variable `outputs` instead of `frames`.

Original bad pattern:

```python
frames.append(state.values["images"])
export_to_video(outputs, "waypoint-v1-5.mp4", fps=60)
```

Fixed pattern:

```python
frames.extend(state.values["images"])
export_to_video(frames, "waypoint-v1-5.mp4", fps=60)
```

`test1.py` later got progress prints and `NUM_FRAMES` support. It currently:

- Loads `Overworld/Waypoint-1.5-1B`.
- Uses `torch_dtype=torch.bfloat16`.
- Applies inference patches.
- Compiles transformer with `mode="reduce-overhead"`.
- Seeds from the Overworld starter image at `1024x512`.
- Generates `NUM_FRAMES`, default `30`.
- Writes `waypoint-v1-5.mp4`.

Working command:

```bash
NUM_FRAMES=1 python test1.py
```

Successful output included:

```text
Generated frame 1/1
Exporting video...
Wrote waypoint-v1-5.mp4
```

## WSL / CUDA / Compiler Lessons

The user had CUDA accessible, but the project hit several WSL/PyTorch setup issues:

### Missing `accelerate`

Error:

```text
Loading and dispatching requires `accelerate`
```

Fix:

```bash
uv pip install accelerate
```

### Missing `einops`

Remote model code imports `einops`.

Fix:

```bash
uv pip install einops ftfy
```

`ftfy` was warned by the model code; `einops` was the actual fatal missing import.

### FlashInfer / fbgemm warnings

The model code often warns:

```text
This modeling file might require: flashinfer, fbgemm_gpu
```

These were not fatal in the successful runs. FlashInfer was initially attempted via:

```bash
uv pip install flashinfer-python --index-url https://flashinfer.ai/whl/cu124/torch2.5/
```

That failed because:

- Python 3.14 had no compatible wheel.
- The index was for Torch 2.5 and CUDA 12.4.
- Transformers required Torch >= 2.6 for CVE-2025-32434 mitigation.
- The model needed a newer `BlockMask.from_kv_blocks(..., compute_q_blocks=...)` API, eventually satisfied by Torch 2.12.1+cu126 in the user's environment.

Conclusion: do not force FlashInfer unless matching Python/Torch/CUDA wheels are known. It is optional/performance-related for the current scripts.

### Missing C compiler

`torch.compile` / Triton failed with:

```text
RuntimeError: Failed to find C compiler
```

Fix in WSL:

```bash
sudo apt update
sudo apt install build-essential
```

### Missing Python.h

After installing `gcc`, compile failed with:

```text
fatal error: Python.h: No such file or directory
```

This was related to Python dev headers. Moving to Python 3.12 via `uv` resolved the practical issue because `uv` managed Python includes headers at:

```text
~/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/include/python3.12/Python.h
```

### Torch 2.5 security block

When using Python 3.12 with Torch 2.5.1, Transformers refused to load `.bin` weights:

```text
Due to a serious vulnerability issue in torch.load ... require users to upgrade torch to at least v2.6
```

Fix: use Torch >= 2.6.

### Torch 2.6 FlexAttention API mismatch

Torch 2.6.0 had:

```text
BlockMask.from_kv_blocks(... no compute_q_blocks ...)
```

Model code called:

```python
BlockMask.from_kv_blocks(..., compute_q_blocks=False)
```

Fix: use a newer PyTorch. The user eventually verified `torch 2.12.1+cu126`, which includes `compute_q_blocks`.

## Hugging Face Cache / Model Storage

Hugging Face model files are stored under:

```text
~/.cache/huggingface/hub/
```

For the 720p model:

```text
~/.cache/huggingface/hub/models--Overworld--Waypoint-1.5-1B/
```

For the 360p model:

```text
~/.cache/huggingface/hub/models--Overworld--Waypoint-1.5-1B-360P/
```

Remote model code is cached under:

```text
~/.cache/huggingface/modules/diffusers_modules/local/Overworld--Waypoint-1.5-1B/
```

If relocating cache:

```bash
export HF_HOME=/mnt/d/huggingface-cache
python test1.py
```

## Architecture Learnings

A dedicated architecture summary was written to:

```text
architecture.md
```

Key points:

### High-level model structure

The system is not a single plain LLM. It is a modular world/video generation pipeline:

```text
Prompt text
  -> tokenizer
  -> UMT5 text encoder
  -> prompt embeddings

Starter image
  -> streaming temporal VAE encoder
  -> latent frame
  -> transformer KV cache context

Controller input
  -> one-hot buttons + mouse + scroll
  -> controller embedding

Random latent noise
  -> Overworld world transformer / rectified-flow denoiser
  -> denoised latent frame
  -> streaming temporal VAE decoder
  -> RGB frame
```

### 720p Diffusers model components

The 720p model index declares:

| Component | Source | Role |
|---|---|---|
| `tokenizer` | `google/umt5-xl` | Converts prompt text to token IDs. |
| `text_encoder` | `google/umt5-xl` / `UMT5EncoderModel` | Converts prompt tokens into embeddings. |
| `transformer` | `Overworld/Waypoint-1.5-1B/transformer` | Main world model. |
| `vae` | `Overworld/Waypoint-1.5-1B/vae` | Streaming temporal autoencoder. |

### Important 720p config values

```text
channels: 32
height: 16
width: 32
patch: [2, 2]
vae_scale_factor: 16
tokens_per_frame: 512
d_model: 2048
n_layers: 24
n_heads: 32
n_kv_heads: 16
local_window: 16
global_window: 128
global_attn_period: 4
temporal_compression: 4
inference_fps: 60
base_fps: 15
```

For 720p script dimensions:

```text
latent_H = 16 * 2 = 32
latent_W = 32 * 2 = 64
pixel_H = 32 * 16 = 512
pixel_W = 64 * 16 = 1024
```

The model therefore uses a `1024x512` starter image, not conventional 1280x720.

### UMT5-XL

`google/umt5-xl` is a text encoder, not a chat LLM in this pipeline. It turns prompt text into embeddings.

However, the visible transformer config had:

```text
prompt_conditioning: null
```

So, for this snapshot, prompt embeddings are loaded/prepared but may not actively affect the visible block path. In practice, changing seed image and controls has clearer effect than changing prompt.

### Starting image vs text

The practical conditioning path is image/video + controls. For 360p, prompt conditioning is explicitly absent in runtime:

```text
prompt_encoder is not initialized
```

For 720p Diffusers, UMT5 loads but prompt conditioning appears disabled by config.

### KV cache

The model uses a KV cache like an LLM, but with latent frame tokens instead of text tokens. Each 720p latent frame contributes:

```text
512 tokens
```

Local/global attention windows are:

```text
local: 16 * 512 = 8192 tokens
global: 128 * 512 = 65536 tokens
```

This cache is a major contributor to VRAM use.

### Rectified-flow denoising

Each generated frame starts from random latent noise and is denoised through a fixed sigma schedule:

```text
[1.0, 0.9, 0.75, 0.3, 0.0]
```

Update rule:

```python
x = x + dsigma * v
```

where `v` is the transformer-predicted velocity/update direction.

### VAE

The VAE is `ChunkedStreamingTAEHV`, a streaming temporal autoencoder:

```text
RGB frames <-> 32-channel latent frames
```

It uses temporal compression/upscaling and maintains streaming state.

## RAM / VRAM Learnings

The model uses both VRAM and system RAM.

VRAM is used for:

```text
model weights
VAE weights
KV cache
active tensors
attention buffers
compiled CUDA kernels/workspaces
generated frame tensors
```

System RAM is used for:

```text
Python process and objects
checkpoint loading buffers
model metadata/configs
Torch compile graphs
Triton/Inductor generated code
autotune data
pygame/window buffers
CPU-side frame arrays
Linux/WSL filesystem cache
```

Even with enough VRAM, system RAM will still be used. More VRAM reduces OOM risk and offload pressure, but it does not eliminate Python/Torch/OS RAM use.

Rough VRAM conclusions:

```text
8 GB:
  360p works reasonably.
  720p runs but is tight and slow; CUDA graphs caused allocation failures.

12 GB:
  likely more stable for 720p.

16 GB:
  practical comfort point for 720p.
  likely much better for interactive experiments.

24 GB+:
  diminishing returns for this 1B model unless increasing resolution/context/users.
```

For an A40 48 GB server, the expectation is that 720p should be much less fragile, with enough headroom for model, KV cache, compile workspaces, and a remote streaming server.

## BF16 and Quantization

The scripts use bf16:

```python
torch_dtype=torch.bfloat16
```

The `world_engine` runtime also defaults to:

```python
dtype=torch.bfloat16
```

Logs confirmed that some numerically sensitive modules stay fp32:

```text
NoiseConditioner: requested dtype cast ignored; keeping torch.float32
OrthoRoPEAngles: requested dtype cast ignored; keeping torch.float32
```

The `world_engine` runtime supports runtime quantization strings:

```text
intw8a8
fp8w8a8
nvfp4
```

The user tried quantization and observed that performance did not improve and load time increased. Explanation:

```text
load bf16 weights
replace eligible Linear layers
quantize/copy weights
warm up/autotune quantized kernels
then compile/generate
```

Quantization helps weight memory and some matmul paths, but not all memory:

```text
KV cache
VAE memory
attention temporary memory
compiled kernel cache
Python/Torch compile RAM
```

## 360p Model Findings

The 360p checkpoint:

```text
Overworld/Waypoint-1.5-1B-360P
```

is not a Diffusers ModularPipeline. It contains only:

```text
.gitattributes
README.md
config.yaml
model.safetensors
```

It must be used with:

```text
Overworldai/world_engine
```

The model card says it is intended for Overworld's interactive runtime stack.

Key 360p config values:

```text
tokens_per_frame: 128
height: 8
width: 16
d_model: 2048
n_layers: 24
n_heads: 32
n_kv_heads: 16
temporal_compression: 4
inference_fps: 60
prompt_conditioning: null
```

The 360p checkpoint downloaded:

```text
model.safetensors ~3.72 GB
TAEHV autoencoder ~22.8 MB
```

## `test2-360p.py`

Purpose:

```text
Batch/scripted 360p generation using world_engine.
```

It:

- Loads `WorldEngine("Overworld/Waypoint-1.5-1B-360P")`.
- Tries `engine.set_prompt(...)`, but catches the prompt encoder error and continues without prompt conditioning.
- Loads a seed image at `640x360`.
- Appends/repeats seed frames.
- Generates scripted controls.
- Exports `waypoint-360p.mp4`.

A successful 360p run reached:

```text
Generating step 1/1
Exporting 8 frames to waypoint-360p.mp4
```

The export initially failed due to missing `imageio`/`imageio-ffmpeg`, then was fixed by adding/installing those packages and using `imageio` directly.

## `test3-interactive.py`

Purpose:

```text
Live local interactive 360p viewer using pygame + world_engine.
```

Architecture:

```text
main thread:
  pygame window/input
  display latest queued frame

worker thread:
  calls engine.gen_frame(ctrl=...)
  pushes returned frames into a small queue
```

Important details:

- Uses `WorldEngine`.
- Defaults to `Overworld/Waypoint-1.5-1B-360P`.
- Uses `CtrlInput`.
- Dynamically checks whether `CtrlInput` supports `scroll`; installed version uses `scroll_wheel`, so scroll is not passed if unsupported.
- Disables/re-wraps `world_engine` compiled methods to set `triton.cudagraphs=False`, because CUDA graph trees crashed when used from a background thread.
- `FRAME_STRIDE` defaults to `2`, keeping every other returned frame to reduce queue pressure.
- `MOUSE_SENSITIVITY` defaults to `0.025`.

Controls:

```text
W/A/S/D
Mouse look
Left/right click
Space
Shift
Esc / window close
```

Important bugs fixed:

1. `CtrlInput.__init__()` did not support `scroll`.
2. Worker initially printed empty exceptions; full traceback printing was added.
3. TorchInductor CUDA graph thread-local assertion:

```text
AssertionError in cudagraph_trees.py
```

was worked around by disabling CUDA graphs and re-wrapping compiled `world_engine` functions before use.

360p eventually worked interactively.

Mouse sensitivity issue:

The script clamps mouse input:

```python
np.clip(dx * MOUSE_SENSITIVITY, -1.0, 1.0)
```

so very high sensitivity values saturate. Later versions use bigger clamps in the 720p script; 360p still clips to `[-1, 1]`.

## `test4-720p-interactive.py`

Purpose:

```text
Live local interactive 720p-ish viewer using Diffusers ModularPipeline + pygame.
```

It mirrors the 360p interactive structure but uses:

```python
ModularPipeline.from_pretrained("Overworld/Waypoint-1.5-1B", trust_remote_code=True)
pipe.load_components(device_map="cuda", torch_dtype=torch.bfloat16, trust_remote_code=True)
pipe.transformer.apply_inference_patches()
pipe.transformer.compile(...)
```

Default env vars:

```text
MODEL_ID=Overworld/Waypoint-1.5-1B
PROMPT="An explorable world"
DISPLAY_SCALE=0.75
TARGET_FPS=60
QUEUE_FRAMES=4
MOUSE_SENSITIVITY=0.05
MOUSE_CLAMP=2.0
COMPILE_MODE=reduce-overhead
DISABLE_CUDAGRAPHS=1
```

The script now compiles in one of two ways:

If CUDA graphs disabled:

```python
pipe.transformer.compile(
    fullgraph=True,
    dynamic=False,
    options={"triton.cudagraphs": False},
)
```

If CUDA graphs enabled:

```python
pipe.transformer.compile(
    fullgraph=True,
    mode=COMPILE_MODE,
    dynamic=False,
)
```

Important lesson: `torch.compile` does not allow `mode` and `options` at the same time.

### Test4 results

Successful run:

```text
Loaded pipeline in 21.51s
Loading seed image at 1024x512
Generating initial state...
Seeded world in 61.35s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=4, elapsed=2.90s
Generated 4 image(s), total=8, elapsed=5.51s
Generated 4 image(s), total=12, elapsed=1.80s
...
```

Input capture worked:

```text
buttons=[1]   # left click
buttons=[68]  # D
buttons=[65]  # A
```

Mouse initially showed:

```text
mouse=(0.0, 0.0)
```

Likely because pygame did not capture/lock relative mouse movement. Suggested improvement:

```python
pygame.event.set_grab(True)
pygame.mouse.set_visible(False)
```

### Test4 performance conclusion

720p runs, but on the user's RTX 4060 Laptop GPU it is too slow for real-time interaction:

```text
4 images every ~2-3 seconds
~1.3-2 generated frames/sec
```

It is hardware-limited. The display can run at 60 FPS, but new generated frames arrive slowly.

### Test4 CUDA graph failures

Before disabling CUDA graphs directly in compile options, errors included:

```text
CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED
torch/_inductor/cudagraph_trees.py
cudaErrorStreamCaptureInvalidated
```

Directly passing `options={"triton.cudagraphs": False}` to `pipe.transformer.compile` was necessary; global config alone was insufficient.

If stale compiled artifacts persist, suggested clear:

```bash
rm -rf /tmp/torchinductor_$USER
```

## `test5-http`

Purpose:

```text
Remote interactive prototype for running the model on a GPU server, such as an A40 48 GB, and controlling/viewing from a client.
```

Files:

```text
test5-http/server.py
test5-http/client.py
test5-http/README.md
test5-http/requirements.txt
```

### Server

`server.py`:

- Uses FastAPI.
- Exposes `/health`.
- Exposes WebSocket `/ws`.
- Loads the 720p Diffusers model once.
- Owns the global `WorldSession`, including model and `state`.
- Receives JSON messages:

```json
{"type": "seed", "prompt": "...", "seed_image": "...optional..."}
{"type": "control", "buttons": [87], "mouse": [0.0, 0.0]}
{"type": "reset"}
```

- Sends:

```json
{"type": "hello", "model_id": "..."}
{"type": "seeded", "width": ..., "height": ..., "frames": ["base64 jpeg", ...]}
{"type": "frame", "width": ..., "height": ..., "jpeg": "base64 jpeg"}
{"type": "error", "message": "..."}
```

Server uses:

```python
asyncio.to_thread(session.generate, control)
```

to avoid blocking the FastAPI event loop during model generation.

It serializes generation with:

```python
asyncio.Lock()
```

so only one generate/seed operation mutates the global state at a time.

### Client

`client.py`:

- Uses pygame for input/display.
- Uses `websocket-client` for the WebSocket.
- Sends seed request on startup.
- Captures W/A/S/D, mouse movement, clicks, Space, Shift.
- Sends controls at `SEND_HZ`, default `8`.
- Receives JPEG frames, decodes them, puts them in a frame queue, displays latest.
- Defaults to:

```text
WS_URL=ws://127.0.0.1:8000/ws
DISPLAY_SCALE=0.75
TARGET_FPS=60
SEND_HZ=8
QUEUE_FRAMES=8
MOUSE_SENSITIVITY=0.05
MOUSE_CLAMP=2.0
GRAB_MOUSE=1
```

Run server:

```bash
python test5-http/server.py
```

Run client:

```bash
WS_URL=ws://SERVER_IP:8000/ws python test5-http/client.py
```

`test5-http` has been syntax-checked but not model-run in this environment.

## Hardware Discussion

The user asked about:

- RTX 5050 8 GB.
- RTX 5060 Ti 16 GB.
- Server GPU A40 48 GB.

Main conclusion:

```text
RTX 4060 Laptop 8 GB:
  360p practical.
  720p runs slowly and is not real-time.

RTX 5050 8 GB:
  likely same VRAM limit class; 360p maybe usable, 720p still tight.

RTX 5060 Ti 16 GB:
  much better target for 720p because VRAM headroom matters a lot.

A40 48 GB:
  should remove most memory pressure; good target for server-side 720p experiments.
```

VRAM helps most up to about 16 GB for this 1B 720p model. Beyond that, returns are likely diminishing unless:

- Increasing context/session count.
- Running multiple users.
- Increasing resolution.
- Using heavier models.

## Important Error Messages and Meanings

### `No module named pip`

The initial `.venv` had no pip. Used `uv pip` instead.

### `CUDA out of memory` without compile

Skipping `torch.compile` made FlexAttention fall back to a huge unfused attention matrix:

```text
flex_attention called without torch.compile()
CUDA out of memory. Tried to allocate 4.03 GiB.
```

Compilation is important for this model.

### `Failed to find C compiler`

Install build tools.

### `Python.h: No such file`

Need Python dev headers or use `uv` managed Python with headers.

### `torch.load` CVE requiring Torch >= 2.6

Upgrade Torch.

### `compute_q_blocks` unexpected keyword

Torch too old for model's FlexAttention API.

### `prompt_encoder is not initialized`

360p `world_engine` checkpoint/runtime has no prompt encoder despite script attempting prompt setup. Continue without prompt conditioning.

### `CtrlInput.__init__() got unexpected keyword argument 'scroll'`

Installed `world_engine.CtrlInput` uses `scroll_wheel` internally and constructor did not accept `scroll`. The script now only passes supported args.

### CUDA graph thread assertion

`world_engine` generation in a background thread hit:

```text
AssertionError in torch/_inductor/cudagraph_trees.py
```

Workaround: disable/re-wrap compiled methods with `triton.cudagraphs=False`.

### CUDA graph allocation failure in 720p Diffusers

720p hit:

```text
CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED
cudaErrorStreamCaptureInvalidated
```

Workaround: compile transformer with:

```python
options={"triton.cudagraphs": False}
```

## Current Known Limitations

1. 720p interactive is slow on the current laptop GPU.
2. Mouse relative movement may need mouse grab improvements in `test4` and remote client.
3. Prompt conditioning likely has little/no effect in both current 360p and visible 720p paths.
4. Click button IDs are guessed as `1` and `2`; keyboard IDs use ASCII/virtual-key-like values:

```text
W = 87
A = 65
S = 83
D = 68
Space = 32
Shift = 16
Left click = 1
Right click = 2
```

5. Server prototype currently uses one global session/state. It is not multi-user safe beyond serialized single-session usage.
6. WebSocket frames are base64 JPEG JSON messages, which is easy to debug but not the lowest-latency/lowest-overhead transport. WebRTC or binary WebSocket frames would be better later.

## Commands Cheat Sheet

### 720p video generation

```bash
NUM_FRAMES=1 python test1.py
```

### 360p batch

```bash
SCRIPTED=1 NUM_STEPS=1 python test2-360p.py
```

### 360p local interactive

```bash
python test3-interactive.py
```

Useful:

```bash
QUEUE_FRAMES=2 FRAME_STRIDE=4 python test3-interactive.py
MOUSE_SENSITIVITY=0.05 python test3-interactive.py
```

### 720p local interactive

```bash
python test4-720p-interactive.py
```

Useful:

```bash
DISPLAY_SCALE=0.5 python test4-720p-interactive.py
QUEUE_FRAMES=2 python test4-720p-interactive.py
DISABLE_CUDAGRAPHS=1 python test4-720p-interactive.py
```

### Remote server

```bash
python test5-http/server.py
```

or:

```bash
cd test5-http
python server.py
```

### Remote client

```bash
WS_URL=ws://SERVER_IP:8000/ws python test5-http/client.py
```

Same machine:

```bash
WS_URL=ws://127.0.0.1:8000/ws python test5-http/client.py
```

### Clear TorchInductor cache

```bash
rm -rf /tmp/torchinductor_$USER
```

Use if stale compiled artifacts appear to ignore changed compile options.

## Context For A New AI Agent

You are continuing work in:

```text
/home/fuser/files/overworld-1_5
```

The user is experimenting with Overworld Waypoint 1.5 interactive world models on WSL/Windows with NVIDIA CUDA. They want to learn while building. They have two active model tracks:

1. `Overworld/Waypoint-1.5-1B` via Diffusers `ModularPipeline`.
2. `Overworld/Waypoint-1.5-1B-360P` via `world_engine`.

The most important scripts are:

```text
test1.py                    # working 720p-ish batch/video generation
test2-360p.py               # working 360p batch world_engine generation
test3-interactive.py        # working-ish local 360p pygame interactive
test4-720p-interactive.py   # local 720p Diffusers interactive, works but slow on 8 GB GPU
test5-http/server.py        # FastAPI WebSocket server prototype for remote 720p
test5-http/client.py        # pygame WebSocket client prototype
architecture.md             # detailed model architecture notes
CONTEXT.md                  # this handoff file
```

Critical technical facts:

- The 360p checkpoint is not a Diffusers pipeline; do not try `ModularPipeline.from_pretrained("Overworld/Waypoint-1.5-1B-360P")`.
- The 360p checkpoint requires `world_engine`.
- The 720p checkpoint works with Diffusers `ModularPipeline`.
- `torch.compile` is important because FlexAttention without compile can OOM.
- CUDA graphs caused crashes in both threaded world_engine and 720p Diffusers paths. Scripts currently disable CUDA graphs for interactive/threaded use.
- Do not pass both `mode` and `options` to `torch.compile`; PyTorch rejects that.
- Prompt conditioning appears disabled/null for these checkpoints. Changing seed image and controls is more reliable than changing text.
- The user's laptop GPU can run 720p but not smoothly. 360p is the realistic local interactive target.
- The user is considering an A40 48 GB server for remote 720p interactive; `test5-http` is the starting point.

If continuing:

1. For local 360p issues, inspect `test3-interactive.py`.
2. For local 720p issues, inspect `test4-720p-interactive.py`.
3. For server/client work, inspect `test5-http/server.py`, `test5-http/client.py`, and `test5-http/README.md`.
4. Prefer making small changes and preserving the working scripts.
5. If testing commands that launch GPU workloads, the managed sandbox may not have GPU access; the user may need to run them in their WSL shell.
6. When debugging output, focus on the final fatal traceback. Many warnings are expected:

```text
trust_remote_code enabled
UMT5 unexpected decoder weights
fbgemm_gpu/flashinfer warnings
local_dir_use_symlinks deprecated
NoiseConditioner dtype cast ignored
OrthoRoPEAngles dtype cast ignored
```

Expected user preferences:

- They want direct explanations and to learn the reasoning.
- They often paste terminal output and ask to "read output".
- They prefer implementing and testing iteratively.
- They may interrupt and rerun commands often.

Recommended next technical improvements:

1. Test `test5-http` on the A40 server.
2. Convert WebSocket JSON/base64 frames to binary JPEG frames for lower overhead.
3. Add explicit server-side frame generation loop with latest-control state, instead of one generation per client control message.
4. Add mouse grab to `test4` if mouse deltas remain zero.
5. Add session IDs if supporting multiple users.
6. Add a `/reset` or client key command to reseed world state.
7. Consider WebRTC later for lower-latency streaming.

