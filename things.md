• By default, Hugging Face stores downloaded model files in your home cache inside WSL:

  ~/.cache/huggingface/hub/

  For this model, expect a folder roughly like:

  ~/.cache/huggingface/hub/models--Overworld--Waypoint-1.5-1B/

  The actual large files are usually under that folder’s blobs/ directory, with snapshots referenced from
  snapshots/.

  You can check the size with:

  du -sh ~/.cache/huggingface/hub/models--Overworld--Waypoint-1.5-1B

  Or see all Hugging Face cache usage:

  du -sh ~/.cache/huggingface ~/.cache/huggingface/hub/*

  In Windows Explorer, your WSL home is accessible at something like:

  \\wsl$\Ubuntu\home\<your-linux-username>\.cache\huggingface\hub

  If you want to move it to another drive, set HF_HOME before running Python:

  export HF_HOME=/mnt/d/huggingface-cache
  python test1.py

  Then future downloads will go under:

  /mnt/d/huggingface-cache/hub/



  ---




I read it. The model is loading now; the crash is from this part:

```text
RuntimeError: Failed to find C compiler. Please specify via CC environment variable
```

That happens because [test1.py:12](/home/fuser/files/overworld-1_5/test1.py:12) calls:

```python
pipe.transformer.compile(fullgraph=True, mode="max-autotune", dynamic=False)
```

`torch.compile` uses Triton/Inductor, which needs a C compiler like `gcc` inside WSL. Your WSL currently has neither `gcc` nor `cc`.

I changed [test1.py](/home/fuser/files/overworld-1_5/test1.py:1) so it skips `torch.compile` when no compiler exists:

```python
if shutil.which("cc") or shutil.which("gcc"):
    pipe.transformer.compile(fullgraph=True, mode="max-autotune", dynamic=False)
else:
    print("Skipping torch.compile because no C compiler was found.")
```

Now try:

```bash
python test1.py
```

It may run slower, but it should get past this specific compiler error.

To enable the faster compiled path later, install build tools in WSL:

```bash
sudo apt update
sudo apt install build-essential
```

Then rerun `python test1.py`; it should detect `gcc` and use `torch.compile`. The `fbgemm_gpu, flashinfer` message is still only a warning unless it becomes the actual traceback.













I read the output you pasted.

The actual failure was:

```text
RuntimeError: Failed to find C compiler
```

So the model/dependencies got much farther than before. It failed when `torch.compile(...)` tried to generate optimized kernels and could not find `gcc`/`cc` in WSL.

I already changed `test1.py` to skip `torch.compile` if no compiler is installed. Run it again:

```bash
python test1.py
```

If you get a new error, paste the last 30-50 lines. If you want the faster compiled path, install the compiler tools:

```bash
sudo apt update
sudo apt install build-essential
```


The new output says the script got past loading, but failed because we skipped `torch.compile`:

```text
Skipping torch.compile because no C compiler was found.
...
flex_attention called without torch.compile()
...
CUDA out of memory. Tried to allocate 4.03 GiB. GPU 0 has a total capacity of 8.00 GiB
```

Meaning: without `torch.compile`, PyTorch uses an unfused attention implementation that needs much more VRAM. On your 8 GB GPU, that blows up during the first pipeline call.

The next fix is to install a C compiler in WSL so the script can use the fused/compiled attention path:

```bash
sudo apt update
sudo apt install build-essential
```

Then confirm:

```bash
which gcc
```

Then rerun:

```bash
python test1.py
```

The first compiled run may be slow because it builds optimized kernels. That is expected. After that, it should use much less memory than the uncompiled fallback.

Also close anything else using GPU memory on Windows before running. This model is tight on an 8 GB card.


# RAM Offloading

Yes, but there are two different things people mean by “RAM offloading”:

1. **Model offloading**
   Some model weights live in system RAM and are copied to VRAM only when needed. This reduces steady VRAM usage, but it is slower because data moves over PCIe.

2. **Activation/attention memory**
   Temporary tensors created while running the model. Your current crash is mostly this kind:

```text
flex_attention called without torch.compile()
CUDA out of memory. Tried to allocate 4.03 GiB
```

That means skipping `torch.compile` made attention use a huge unfused temporary tensor. RAM offloading may not fix that specific allocation, because the failing tensor is needed on the GPU during attention.

For this model, the best first fix is still:

```bash
sudo apt update
sudo apt install build-essential
```

Then rerun so `torch.compile` works. Compiled/fused attention should use much less VRAM.

The current code uses:

```python
pipe.load_components(
    device_map="cuda",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)
```

That means “put components on CUDA.” To try CPU/RAM offloading through Accelerate, change it to something like:

```python
pipe.load_components(
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    max_memory={0: "7GiB", "cpu": "24GiB"},
)
```

How it works:

```text
GPU VRAM: hot layers/components, active tensors
System RAM: overflow weights
PCIe bus: copies weights between RAM and VRAM as execution moves
```

Tradeoff: lower VRAM pressure, slower generation.

But for your exact error, I would not try offloading first. I’d install `build-essential`, let `torch.compile` run, and only then use `device_map="auto"`/`max_memory` if you still hit OOM. Your 8 GB GPU is tight, and the unfused attention path is the immediate problem.



1. RAM offloading usually means **CPU RAM**, yes.

Your model has several kinds of memory use:

```text
Model weights          = the learned numbers of the model
Activations/tensors    = temporary data created while generating
KV cache               = memory of previous tokens/frames/states
```

Normally, with `device_map="cuda"`, most/all of that lives in GPU VRAM.

With RAM/CPU offloading, some **model weights** stay in normal system RAM. When the GPU needs a layer/component, PyTorch/Accelerate copies that chunk from CPU RAM to GPU VRAM, runs it, then may move it back out.

So the tradeoff is:

```text
Less VRAM used
More CPU RAM used
Slower runtime because data moves CPU RAM <-> GPU VRAM
```

It does **not** magically make GPU computations happen in RAM. The GPU still needs the active layer and temporary tensors in VRAM while computing. That is why offloading may not fix every out-of-memory error.

2. `build-essential` installs the basic Linux C/C++ build toolchain:

```text
gcc
g++
make
libc development headers
other standard compile tools
```

It is not “CUDA libraries” by itself. It is the normal compiler toolchain that programs use to build native code.

PyTorch uses it because `torch.compile` often generates optimized machine code at runtime. In your case, the model uses `flex_attention`. With `torch.compile`, PyTorch/Triton can generate a fused GPU kernel for that attention operation.

A “fused kernel” means several operations get combined into one efficient GPU program, avoiding huge intermediate tensors.

Without compile, PyTorch fell back to the unfused/math version. Your log said:

```text
flex_attention called without torch.compile()
this will use an unfused implementation that materializes the full scores matrix
```

“Materializes the full scores matrix” means it creates a large temporary attention matrix in VRAM. That is the 4.03 GiB allocation that crashed.

So the difference is roughly:

```text
With torch.compile:
  Generate optimized fused GPU kernel
  Avoid huge temporary attention matrix
  Needs gcc/cc available during compilation

Without torch.compile:
  Use generic fallback implementation
  Creates huge intermediate tensors
  Needs much more VRAM
```

That is why I’m pushing `build-essential` before RAM offloading. Your failure is not primarily “the model weights don’t fit”; it is “the fallback attention path uses too much temporary VRAM.”


Mostly, yes:

```text
GPU computes using VRAM
CPU computes using system RAM
```

The GPU cannot use normal CPU RAM as if it were VRAM at full speed. It can access/copy data from CPU RAM over PCIe, but that is much slower than using its own VRAM.

Think of it like this:

```text
CPU RAM      large, slower for GPU, connected through PCIe
GPU VRAM     smaller, very fast, directly attached to GPU
```

For NVIDIA/CUDA workloads, tensors usually have a device:

```python
tensor.device
```

Examples:

```text
cpu       -> stored in system RAM, operated on by CPU
cuda:0    -> stored in GPU VRAM, operated on by GPU 0
```

If a CUDA operation needs a tensor, that tensor generally must be on `cuda:0`, meaning in VRAM. If it is on CPU, PyTorch has to copy it to GPU first:

```python
tensor = tensor.to("cuda")
```

RAM offloading works by keeping inactive model parts in CPU RAM, then moving them into VRAM when needed:

```text
Layer 1 in VRAM -> run -> move out
Layer 2 copied from RAM to VRAM -> run -> move out
Layer 3 copied from RAM to VRAM -> run -> move out
```

But while a layer is running, the GPU still needs:

```text
that layer's weights in VRAM
input/output tensors in VRAM
temporary tensors in VRAM
```

So CPU RAM can help store inactive stuff, but it cannot replace VRAM for the active computation. That is why offloading helps with model-size memory, but not always with temporary attention allocations like your 4 GB OOM.



# PyTorch config


`torch.compile(..., mode=...)` controls how aggressively PyTorch tries to optimize your model.

Your script now uses:

```python
pipe.transformer.compile(
    fullgraph=True,
    mode="reduce-overhead",
    dynamic=False,
)
```

**`mode="reduce-overhead"`** means: spend some compile effort to make repeated calls faster, but don’t do the most expensive autotuning search.

For your case, the modes are roughly:

```text
"default"
Balanced compile time and runtime speed.

"reduce-overhead"
Good for repeated inference calls.
Uses CUDA graphs where possible to reduce Python/launch overhead.
Usually less compile-heavy than max-autotune.

"max-autotune"
Tries many kernel/GEMM options to find the fastest.
Can use lots of RAM/VRAM during compile.
Can take much longer.
May not help on smaller/laptop GPUs.
```

The warning you got:

```text
Not enough SMs to use max_autotune_gemm mode
```

means your GPU does not have enough streaming multiprocessors for one of the aggressive `max-autotune` paths. So PyTorch was doing extra work for an optimization strategy that your GPU could not really use.

For this model, compile matters because of FlexAttention. Without compile, PyTorch may fall back to a memory-heavy attention implementation. With compile, it can generate a fused kernel that avoids large intermediate tensors.

So the practical behavior is:

```text
First run:
  slow, high CPU/RAM usage, compiles kernels

Later calls in same process:
  faster, lower Python overhead, less wasteful attention execution
```

`reduce-overhead` is a reasonable mode for your GPU because you need compilation for memory efficiency, but `max-autotune` was too aggressive.





# Python config

That output confirms the environment problem:

```text
You require CPython 3.14 (`cp314`)
...
flashinfer-python wheels: cp39, cp310, cp311, cp312
```

So `flashinfer-python` does **not** support your Python 3.14 venv. It has wheels for Python 3.9-3.12.

Also this index is for a very specific stack:

```bash
https://flashinfer.ai/whl/cu124/torch2.5/
```

That means CUDA 12.4 + Torch 2.5. Your earlier environment showed Torch 2.12.1/cu130-ish, so this wheel set does not match your Torch either.

At this point, the pragmatic fix is: recreate the venv with Python 3.12 and use a more standard PyTorch version.

Do this from the project directory:

```bash
deactivate 2>/dev/null || true
rm -rf .venv
uv venv --python 3.12
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install diffusers transformers tensordict accelerate einops ftfy
```

Then confirm:

```bash
python --version
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no cuda")
PY
```

Only after that try FlashInfer, with a matching index. If your Torch is 2.6/cu124, use the matching FlashInfer index, not `torch2.5`. If there is no matching FlashInfer wheel, skip it for now.

Also: `pip` is missing because this uv-created environment does not expose `pip` as a shell command. Use:

```bash
uv pip install ...
```

or:

```bash
python -m pip ...
```

when pip is installed.




Use `--extra-index-url` or `--index-url` directly in `requirements.txt`.

For PyTorch, if you want CUDA wheels from PyTorch’s index:

```txt
--index-url https://download.pytorch.org/whl/cu124

torch
torchvision
```

But that makes **all** packages resolve from that index, which is bad because packages like `diffusers` are on PyPI, not the PyTorch index.

Better pattern:

```txt
--extra-index-url https://download.pytorch.org/whl/cu124

torch
torchvision
diffusers
transformers
tensordict
accelerate
einops
ftfy
```

For FlashInfer, you can add another extra index:

```txt
--extra-index-url https://download.pytorch.org/whl/cu124
--extra-index-url https://flashinfer.ai/whl/cu124/torch2.5/

torch
torchvision
flashinfer-python
diffusers
transformers
tensordict
accelerate
einops
ftfy
```

But only do that if your Python/Torch/CUDA match the FlashInfer URL. Your current Python 3.14 does not.

One important detail: with `uv`, if a package exists only on one special index and depends on `torch`, resolution can get picky. For cleaner control, you can pin the special package:

```txt
--extra-index-url https://flashinfer.ai/whl/cu124/torch2.5/

flashinfer-python==0.2.5+cu124torch2.5
```

Then install with:

```bash
uv pip install -r requirements.txt
```

# Architecture

`google/umt5-xl` is the **text encoder model** being used inside this pipeline.

More specifically, it is likely **UMT5 XL**, a multilingual version of Google’s T5 text-to-text transformer family. In your script, it is not generating text directly. It is used to convert your prompt:

```python
prompt="An explorable world"
```

into numeric embeddings that the world/image generation model can understand.

So the pipeline is roughly:

```text
Prompt text
  -> google/umt5-xl text encoder
  -> prompt embeddings
  -> Overworld world model / transformer
  -> generated frames
  -> video
```

The `XL` means it is a large version of that text encoder. That is why loading it takes memory and time.

The `UNEXPECTED` warnings happen because the checkpoint includes parts that are not needed here, like decoder/language-model-head weights. Your pipeline only needs the encoder side, so those extra weights are ignored.

`google/umt5-xl` is **not really an SLM** in the usual sense.

It is a **text encoder** from the T5/UMT5 family. It is large, but in this pipeline it is not acting like a chat model or standalone language model. It reads your prompt and produces embeddings.

So yes, apart from `google/umt5-xl`, there is another actual model generating the frames.

Your pipeline has roughly these pieces:

```text
1. Text encoder
   google/umt5-xl
   Job: turn prompt text into vectors

2. World / transformer model
   Overworld/Waypoint-1.5-1B transformer
   Job: generate/update the latent world state over time

3. VAE / decoder
   Converts latent representation into visible image frames

4. Pipeline/controller logic
   Handles image input, keyboard/mouse inputs, state, KV cache, frame progression
```

So when you write:

```python
prompt="An explorable world"
```

`umt5-xl` encodes that text. Then the Overworld model uses those text embeddings plus the starter image plus your controls:

```python
button={87}
mouse=(0.0, 0.0)
```

to generate the next visual state/frame.

The “actual frame generator” is mainly the Overworld world model/transformer plus the VAE decoder. `umt5-xl` is the language-conditioning part.




`google/umt5-xl` is **not really an SLM** in the usual sense.

It is a **text encoder** from the T5/UMT5 family. It is large, but in this pipeline it is not acting like a chat model or standalone language model. It reads your prompt and produces embeddings.

So yes, apart from `google/umt5-xl`, there is another actual model generating the frames.

Your pipeline has roughly these pieces:

```text
1. Text encoder
   google/umt5-xl
   Job: turn prompt text into vectors

2. World / transformer model
   Overworld/Waypoint-1.5-1B transformer
   Job: generate/update the latent world state over time

3. VAE / decoder
   Converts latent representation into visible image frames

4. Pipeline/controller logic
   Handles image input, keyboard/mouse inputs, state, KV cache, frame progression
```

So when you write:

```python
prompt="An explorable world"
```

`umt5-xl` encodes that text. Then the Overworld model uses those text embeddings plus the starter image plus your controls:

```python
button={87}
mouse=(0.0, 0.0)
```

to generate the next visual state/frame.

The “actual frame generator” is mainly the Overworld world model/transformer plus the VAE decoder. `umt5-xl` is the language-conditioning part.



## 3

Roughly yes, but with one correction: not every transformer/LLM “needs an encoder.”

There are a few common patterns:

```text
Encoder-only:
  BERT-style models
  Input -> embeddings/features

Decoder-only:
  GPT/Llama-style LLMs
  Previous tokens -> next token

Encoder-decoder:
  T5-style models
  Encoder reads input text
  Decoder generates output text
```

This Overworld pipeline is more like a **conditional generative image/video pipeline**, not a normal text LLM.

Its pieces are roughly:

```text
Prompt text
  -> text tokenizer
  -> text encoder: google/umt5-xl
  -> text embeddings

Starter image
  -> VAE/image encoder
  -> latent image/world state

Controls + previous state + text embeddings
  -> Overworld transformer/world model
  -> next latent state/frame

Latent frame
  -> VAE/image decoder
  -> PIL image/video frame
```

So yes, there is “encoding” and “decoding,” but not one single encoder/decoder pair like a classic seq2seq model.

**Text encoder**
`google/umt5-xl` turns text into embeddings. It does not decode images.

**World model / transformer**
`Overworld/Waypoint-1.5-1B` is the main generative model. It predicts/updates the latent world representation over time.

**VAE image encoder/decoder**
The VAE maps between images and compressed latent tensors:

```text
image -> VAE encoder -> latents
latents -> VAE decoder -> image
```

The reason this exists is that generating directly in pixel space is expensive. The model works in latent space, then the VAE turns latents back into images.

Are the encoder/decoder interchangeable? Usually **not freely**.

You can sometimes swap the text encoder if:

```text
embedding dimension matches
tokenization expectations match
training distribution is compatible
the pipeline code supports it
```

But in practice, the generative model was trained with a specific text encoder or family. Swapping it often breaks quality or fails shape checks.

Same for the VAE decoder. The world model produces latents in a specific latent format. The VAE decoder must understand that latent space. A different decoder usually won’t know what those latents mean.

So the practical answer:

```text
Text encoder: theoretically swappable, practically tied to training
World model: core generator
VAE decoder: must match the latent space
VAE encoder: must match the decoder/world latent format
```

In this repo, treat them as a matched bundle unless the model docs explicitly say a component can be replaced.



# Test


To make it truly interactive, you need to change from “generate a batch, export a video” to a **realtime loop**:

```text
read keyboard/mouse input
  -> send CtrlInput to model
  -> generate next frame batch
  -> display frames immediately
  -> repeat
```

Right now `test2-interactive.py` is only “terminal interactive-ish”: you type `w`, it generates frames, then eventually exports a video. That is not live movement.

A real interactive version needs three pieces:

1. **Input capture**
   Read key states continuously: W/A/S/D, mouse movement, maybe space.
   In Python this could be `pygame`, `pynput`, `keyboard`, or a small game/window library.

2. **Frame display**
   Show generated frames as soon as they are produced.
   The easiest route is usually `pygame` or `opencv.imshow`.
   Since `world_engine` produces 4 frames per `gen_frame()` call, you display those frames sequentially at around 60 FPS.

3. **Generation loop**
   While frames are being displayed, keep sampling the current input state and call:

   ```python
   engine.gen_frame(ctrl=CtrlInput(...))
   ```

   Then append the generated frames to a playback buffer.

The basic architecture looks like:

```text
main thread:
  open window
  poll keyboard/mouse
  display frames from queue at 60 FPS

worker thread:
  read latest controls
  call engine.gen_frame(...)
  push generated frames into queue
```

Why a worker thread? Because model generation is slow/blocking. If you do generation and display on the same thread, the window freezes while the GPU is generating.

So the better design is:

```text
Display loop never blocks on GPU.
GPU loop never waits for rendering except when queue is full.
Controls are shared as latest state.
```

A practical loop:

```text
1. Load model.
2. Seed with starter image/video.
3. Start generation worker.
4. Open display window.
5. Every display tick:
   - read keys/mouse
   - update shared CtrlInput state
   - pop next generated frame from queue
   - draw it
6. Worker:
   - copy latest CtrlInput
   - generate 4 frames
   - put them into queue
```

The main limitation: latency. Since the model returns 4 frames at a time, your input affects the next generated batch, not necessarily the exact frame currently on screen. So you get something like:

```text
input latency = generation time for one chunk + queued frames
```

To keep it responsive, you want:

```text
small frame queue
drop old frames if generation lags
always use latest input
```

So yes, it is doable. The clean next implementation would use `pygame` because it handles both keyboard input and display in one package.



The error was empty because the worker only printed `str(exc)`, and this exception has no message.

I patched [test3-interactive.py](/home/fuser/files/overworld-1_5/test3-interactive.py:139) to print the full traceback from the generation thread.

Run it again:

```bash
python test3-interactive.py
```

Then paste the traceback after:

```text
Generation failed:
```






Yes, disabling CUDA graphs can make it less efficient.

But it is a targeted workaround for this specific crash:

```text
AssertionError
...
torch/_inductor/cudagraph_trees.py
...
Generation failed in Thread-1
```

CUDA graphs are an optimization where PyTorch records a fixed sequence of GPU operations and replays it with lower CPU overhead. That is good for inference loops, but it is also more sensitive to thread-local state, fixed memory addresses, and how the compiled function is called.

In our script, generation is happening in a **background Python thread**. The crash is from CUDA graph tree state inside that worker thread. So the tradeoff is:

```text
CUDA graphs on:
  faster if everything works
  crashes in our threaded generation worker

CUDA graphs off:
  somewhat slower
  likely avoids this specific thread-local CUDA graph crash
```

A better architecture would keep **all model generation on the main thread** and move only display/input elsewhere, or avoid threading and use a single-loop design. But pygame generally wants display/event handling on the main thread, and model generation blocks the UI. So the background worker was the straightforward first interactive version.

Possible next options:

1. Keep CUDA graphs disabled:
   simplest, likely works, lower performance.

2. Move generation to the main thread:
   may allow CUDA graphs, but the window freezes during generation chunks.

3. Use a separate process for generation:
   cleaner isolation than threads, but more code and frame transfer overhead.

4. Patch/inspect `world_engine` compile options:
   maybe use a different `torch.compile` mode/options that avoids cudagraph trees but keeps other fusion.

So yes, it is less efficient than the ideal path. But it does **not** disable `torch.compile` entirely; it only disables the CUDA graph replay optimization. You still get compiled kernels/fused attention.






Yes, it is using both RAM and VRAM, but not in the same way.

**VRAM** is used for:

```text
model weights on GPU
KV cache
active tensors
compiled attention kernels
generated frame tensors
```

**System RAM** is used for:

```text
Python process
loaded checkpoint metadata / CPU-side objects
Torch compile graph/Inductor state
Triton generated code
autotune/compile workspaces
pygame frame queue
WSL/Linux filesystem cache
```

When `torch.compile` runs, RAM can spike hard because PyTorch builds graphs, generates code, compiles kernels, and may autotune choices. That memory is not “the model running on CPU” exactly; it is mostly compile/runtime infrastructure plus cached data.

Why it “doesn’t move”: this line is the clue:

```text
Not enough SMs to use max_autotune_gemm mode
Controls: ...
```

After that, the background worker is likely doing the first `engine.gen_frame(...)`. The window can open and accept input, but the displayed image won’t change until the first generated chunk returns. On a laptop 4060, first compile/generation can take a while.

I patched [test3-interactive.py](/home/fuser/files/overworld-1_5/test3-interactive.py:42) to print:

```text
Generating chunk...
Generated chunk N
```

So now you can tell whether it is inside model generation or truly stuck.

I also added:

```text
FRAME_STRIDE=2
```

by default, so it keeps every other generated frame in the display queue. That reduces queue pressure a bit.

Try a lower-latency run:

```bash
QUEUE_FRAMES=2 FRAME_STRIDE=4 python test3-interactive.py
```

If it prints `Generating chunk...` and then sits, it is compiling/generating. If it eventually prints `Generated chunk 1`, the window should start updating.




# Architecture and hardware

Yes, it is using both, but for different things.

**1. Why it got faster**
Several reasons:

- **HF cache**: model files are already downloaded.
- **OS file cache**: WSL/Linux may keep recently read model files in RAM.
- **TorchInductor/Triton compile cache**: compiled kernels can be reused across runs.
- **First-call warmup**: after the first `gen_frame`, later chunks avoid some one-time setup.
- **My changes**: `FRAME_STRIDE`/small queue reduce display backlog, but they do not make the model itself much faster. Disabling CUDA graphs avoided the crash, but may be slightly less efficient than the ideal path.

**2. Why so much RAM/VRAM if model is only ~4 GB**
The checkpoint file size is not the full runtime memory cost.

Runtime memory includes:

```text
model weights
VAE weights
KV cache for temporal history
temporary activations
attention buffers
Torch compile graphs
Triton generated kernels
CUDA allocator reserved memory
Python/runtime objects
file cache
```

For the 360p model, the checkpoint you downloaded was about `3.72 GB`, but the loaded model likely uses bf16 tensors, CUDA allocator pools, KV cache, and compiled kernels. The KV cache matters a lot because this is a world model with frame history, not a one-shot image model.

Also, high system RAM usage in WSL can include Linux file cache. That memory may show as “used,” but the OS can often reclaim it if needed.

**3. RTX 5050 8 GB vs RTX 5060/5060 Ti 16 GB**
A desktop RTX 5050 with 8 GB would probably behave similar to or a bit worse than your RTX 4060 Laptop depending on power limits and clocks. It may run 360p, but 720p would still be tight. PC Gamer’s RTX 5050 review lists 8 GB GDDR6, 128-bit bus, 320 GB/s bandwidth, and 20 SMs.

For “RTX 5060 16 GB”: double-check the exact card. Sources I found list the desktop RTX 5060 as 8 GB, while the **RTX 5060 Ti** has a 16 GB variant. If you mean **RTX 5060 Ti 16 GB**, that should be much better for this workload because the extra VRAM gives the KV cache, compiled kernels, and temporary tensors room to breathe.

Practical expectation:

```text
RTX 5050 8 GB:
  360p likely usable
  720p probably painful/tight
  less headroom for interactive runtime

RTX 5060 8 GB:
  faster than 5050, but still VRAM-limited

RTX 5060 Ti 16 GB:
  much better fit
  less OOM risk
  better for longer context / higher resolution / smoother interaction
```

For this specific model family, I’d prioritize **VRAM capacity first**, then raw GPU speed. 16 GB is a much more comfortable target than 8 GB.

Sources: RTX 5050 specs/review from PC Gamer: https://www.pcgamer.com/hardware/graphics-cards/nvidia-rtx-5050-review-palit-dual-edition/ and RTX 5060 preview context from Tom’s Hardware: https://www.tomshardware.com/pc-components/gpus/nvidia-rtx-5060-is-up-to-25-percent-faster-than-rtx-4060-with-frame-generation-in-new-gpu-preview






**BF16**
We know it is using bf16 from two places.

In `test1.py` we explicitly used:

```python
torch_dtype=torch.bfloat16
```

In `world_engine`, the constructor default is also bf16:

```python
def __init__(..., dtype=torch.bfloat16, ...)
```

And your logs confirm parts of the model are being cast, while a few numerically sensitive modules refuse the cast:

```text
NoiseConditioner: requested dtype cast ignored; keeping torch.float32
OrthoRoPEAngles: requested dtype cast ignored; keeping torch.float32
```

That means most of the model is bf16, but some helper modules stay fp32 intentionally.

**Quantization**
Yes, quantization is supported by `world_engine`, but it is not automatic unless you ask for it. The constructor has:

```python
WorldEngine(..., quant=None)
```

and our script exposes that as:

```bash
QUANT=... python test3-interactive.py
```

The installed `world_engine` code supports these strings:

```text
intw8a8
fp8w8a8
nvfp4
```

But each has caveats:

```text
intw8a8
  uses gemlite INT8 dynamic kernels
  may reduce memory, but needs compatible gemlite/CUDA setup

fp8w8a8
  uses FP8 weights/activations for eligible Linear layers
  likely best first thing to try on RTX 50-series / 40-series style GPUs

nvfp4
  requires FlashInfer NVFP4 support
  more fragile dependency-wise
```

Try this first:

```bash
QUANT=fp8w8a8 python test3-interactive.py
```

or for batch:

```bash
QUANT=fp8w8a8 SCRIPTED=1 NUM_STEPS=1 python test2-360p.py
```

Important: this is **runtime quantization**. The model loads in bf16, then eligible `nn.Linear` layers are replaced with quantized wrappers. It does not permanently rewrite the checkpoint unless you add separate save/export logic.

Quantization helps mostly with:

```text
linear layer weight memory
some matmul bandwidth
possibly speed
```

It does **not** eliminate:

```text
KV cache memory
VAE memory
attention temporary memory
compiled kernel cache
Python/Torch compile RAM
```

So it can reduce VRAM, but it will not make RAM/VRAM usage proportional to just the `.safetensors` file size.




Quantization can make startup slower because it is doing extra work before generation:

```text
load bf16 weights
replace eligible Linear layers with quantized wrappers
quantize/copy weights
warm up/autotune quantized kernels
then compile/generate
```

So if `QUANT=fp8w8a8` does not improve generation speed or VRAM enough, skip it:

```bash
python test3-interactive.py
```

Before chunks start, time is spent on:

```text
1. Loading model files / constructing modules
2. Moving weights to GPU
3. Optional quantization setup
4. Loading and encoding seed image
5. Compiling torch/Inductor/Triton paths during append_frame and first gen_frame
6. Autotuning kernels
```

The first generated chunk is the slowest. Later chunks should be faster because compiled kernels are cached in-process, and often across runs under `/tmp/torchinductor_*`.

I patched [test3-interactive.py](/home/fuser/files/overworld-1_5/test3-interactive.py:1):

- increased default `MOUSE_SENSITIVITY` from `0.006` to `0.025`
- mapped left click to button `1`
- mapped right click to button `2`
- added timing logs for model load, seed, and each generated chunk

Run:

```bash
python test3-interactive.py
```

Or tune sensitivity higher:

```bash
MOUSE_SENSITIVITY=0.05 python test3-interactive.py
```

If click still “does nothing,” it may be that this model/runtime does not assign visible behavior to button IDs `1` and `2`. W/A/S/D are known because they use keyboard keycodes; mouse buttons are a guess unless Overworld documents the controller mapping.









# Game


The sensitivity stops increasing because our code clips mouse movement:

```python
control.mouse[0] = float(np.clip(dx * MOUSE_SENSITIVITY, -1.0, 1.0))
control.mouse[1] = float(np.clip(dy * MOUSE_SENSITIVITY, -1.0, 1.0))
```

So once `dx * sensitivity` reaches `1.0`, bigger values like `5` or `50` still become just `1.0`. The model only receives a normalized mouse signal between `-1.0` and `1.0`.

We can raise or remove that clamp, but there is no guarantee the model responds meaningfully outside the range it was trained on. A better next tweak is probably to accumulate mouse motion across frames or use a nonlinear curve, rather than just making the raw value huge.

How the model works, simplified:

```text
starter image
  -> encode into latent world state
  -> store it in model memory / KV cache

controls
  -> W/A/S/D/mouse converted to tensors

generation loop
  -> model predicts next latent frame(s)
  -> VAE decodes latents into visible images
  -> display as video
```

So yes: it starts from an image, but it is not simply “image to video” in the usual offline sense. It is closer to:

```text
image-conditioned interactive world rollout
```

The seed image initializes the world. Then each control input asks the model: “given the previous world state and this control signal, what should the next few frames look like?”

The 360p runtime returns chunks of frames, so movement is not instant per rendered frame. Your mouse/WASD input affects the next generated chunk. That creates some input latency.






For the **360p `world_engine` checkpoint you’re using**, practically: **the starting point is image/video conditioning, not text**.

The script tried:

```python
engine.set_prompt("An explorable world")
```

and the runtime returned:

```text
prompt_encoder is not initialized
```

That means this loaded 360p model/runtime does not have a usable prompt encoder attached. Its config also has:

```yaml
prompt_conditioning: null
```

So text is not actively conditioning generation in this setup.

You can still set the environment variable:

```bash
PROMPT="a forest path" python test3-interactive.py
```

but for this 360p checkpoint it will be skipped and probably have no effect.

What you can condition with:

```text
starter image
starter video / repeated frames, if using the runtime directly
keyboard controls
mouse controls
world history / KV cache
```

The 720p Diffusers checkpoint loaded `google/umt5-xl`, but even there the visible config had `prompt_conditioning: null`, so text influence may also be absent or limited in that snapshot.

So the best way to change the scene right now is to change `SEED_IMAGE`:

```bash
SEED_IMAGE=/path/to/my_image.png python test3-interactive.py
```

or use an image URL:

```bash
SEED_IMAGE="https://..." python test3-interactive.py
```






Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
`trust_remote_code` is enabled. Downloading code from Overworld/Waypoint-1.5-1B. Please ensure you trust the contents of this repository
Loading components onto GPU...
`trust_remote_code` is enabled. Downloading code from Overworld/Waypoint-1.5-1B. Please ensure you trust the contents of this repository
This modeling file might require the following packages that were not found in your environment: fbgemm_gpu, flashinfer. Run `pip install fbgemm_gpu flashinfer`
/home/fuser/files/overworld-1_5/.venv/lib/python3.12/site-packages/huggingface_hub/utils/_validators.py:205: UserWarning: The `local_dir_use_symlinks` argument is deprecated and ignored in `hf_hub_download`. Downloading to a local directory does not use symlinks anymore.
  warnings.warn(
The config attributes {'auto_map': {'AutoModel': 'model.WorldModel'}} were passed to WorldModel, but are not expected and will be ignored. Please verify your config.json configuration file.
Fetching 2 files: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00, 4897.03it/s]
Download complete: : 0.00B [00:00, ?B/s]                                                                                                                                                             | 0/2 [00:00<?, ?it/s]
Loading weights: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 243/243 [00:03<00:00, 70.91it/s]
[transformers] UMT5EncoderModel LOAD REPORT from: google/umt5-xl
Key                                                                         | Status     | Details
----------------------------------------------------------------------------+------------+--------
decoder.block.{0...23}.layer.2.DenseReluDense.wo.weight                     | UNEXPECTED |        
decoder.block.{0...23}.layer.1.EncDecAttention.v.weight                     | UNEXPECTED |        
decoder.block.{0...23}.layer.2.DenseReluDense.wi_0.weight                   | UNEXPECTED |        
decoder.block.{0...23}.layer.1.EncDecAttention.q.weight                     | UNEXPECTED |        
decoder.block.{0...23}.layer.0.SelfAttention.v.weight                       | UNEXPECTED |        
decoder.block.{0...23}.layer.0.SelfAttention.q.weight                       | UNEXPECTED |        
decoder.block.{0...23}.layer.0.SelfAttention.o.weight                       | UNEXPECTED |        
decoder.block.{0...23}.layer.{0, 1, 2}.layer_norm.weight                    | UNEXPECTED |        
decoder.block.{0...23}.layer.1.EncDecAttention.k.weight                     | UNEXPECTED |        
decoder.block.{0...23}.layer.0.SelfAttention.relative_attention_bias.weight | UNEXPECTED |        
decoder.block.{0...23}.layer.0.SelfAttention.k.weight                       | UNEXPECTED |        
decoder.block.{0...23}.layer.1.EncDecAttention.o.weight                     | UNEXPECTED |        
decoder.block.{0...23}.layer.2.DenseReluDense.wi_1.weight                   | UNEXPECTED |        
decoder.embed_tokens.weight                                                 | UNEXPECTED |        
decoder.final_layer_norm.weight                                             | UNEXPECTED |        
lm_head.weight                                                              | UNEXPECTED |        

Notes:
- UNEXPECTED:   can be ignored when loading from different task/architecture; not ok if you expect identical arch.
`trust_remote_code` is enabled. Downloading code from Overworld/Waypoint-1.5-1B. Please ensure you trust the contents of this repository
The config attributes {'auto_map': {'AutoModel': 'ae_model.ChunkedStreamingTAEHV'}} were passed to ChunkedStreamingTAEHV, but are not expected and will be ignored. Please verify your config.json configuration file.
Applying inference patches...
Compiling transformer with mode=reduce-overhead...
Loaded pipeline in 21.51s
Loading seed image at 1024x512
Generating initial state...
W0704 00:37:01.415000 224655 .venv/lib/python3.12/site-packages/torch/_inductor/utils.py:1717] [0/0] Not enough SMs to use max_autotune_gemm mode
Seeded world in 61.35s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Controls: W/A/S/D move, mouse look, left/right click, Space, Shift. Esc or close window quits.
Generated 4 image(s), total=4, elapsed=2.90s
Generating frame... buttons=[1] mouse=(0.0, 0.0)
Generated 4 image(s), total=8, elapsed=5.51s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=12, elapsed=1.80s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=16, elapsed=1.97s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=20, elapsed=1.62s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=24, elapsed=2.11s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=28, elapsed=1.77s
Generating frame... buttons=[68] mouse=(0.0, 0.0)
Generated 4 image(s), total=32, elapsed=2.34s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=36, elapsed=1.94s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=40, elapsed=2.56s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=44, elapsed=2.08s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=48, elapsed=2.79s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=52, elapsed=2.24s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=56, elapsed=3.07s
Generating frame... buttons=[65] mouse=(0.0, 0.0)
Generated 4 image(s), total=60, elapsed=2.33s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=64, elapsed=3.10s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=68, elapsed=2.39s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=72, elapsed=3.09s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=76, elapsed=2.35s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=80, elapsed=3.25s
Generating frame... buttons=[] mouse=(0.0, 0.0)
Generated 4 image(s), total=84, elapsed=2.37s
Generating frame... buttons=[] mouse=(0.0, 0.0)




Mostly, yes.

Your log shows the real bottleneck:

```text
Generated 4 image(s), elapsed=2.0-3.2s
```

That means the model produces about:

```text
~1.3 to 2 generated frames/sec
```

Even though the viewer displays at 60 FPS, it has no new frames to show most of the time. So it feels laggy because generation is slow, not because pygame is slow.

Why:

```text
720p checkpoint
8 GB laptop GPU
large transformer
KV cache/history
VAE decode
torch compile/runtime overhead
```

This model family targets 720p on stronger desktop RTX cards. Your 8 GB laptop GPU can run it, but not real-time.

For your hardware, the 360p model is the realistic interactive path. The 720p version is more of a “prove it runs / slow preview” setup.

What can help:

```text
Use 360p for interaction
Use 720p only for slower offline generation
Close other GPU apps
Keep CUDA graphs disabled only if they crash
Try COMPILE_MODE=reduce-overhead/default
Use smaller queue so input lag does not stack up
```

But no script change will turn 2-3 seconds per chunk into real-time 60 FPS on this GPU. You would need substantially more GPU throughput and VRAM headroom, like a desktop 5060 Ti 16 GB or better.



# test4

**Test4 Summary**

`test4-720p-interactive.py` uses the original Diffusers checkpoint:

```text
Overworld/Waypoint-1.5-1B
```

This is the higher-resolution model path, unlike the 360p `world_engine` checkpoint.

What worked:

```text
Pipeline loaded successfully
Components loaded onto GPU
Inference patches applied
Transformer compiled
Seed image loaded at 1024x512
Initial world state generated
Interactive pygame window opened
Keyboard/click inputs were captured
Frames were generated continuously
```

The important successful log lines:

```text
Loaded pipeline in 21.51s
Loading seed image at 1024x512
Seeded world in 61.35s
Generated 4 image(s), total=4, elapsed=2.90s
Generated 4 image(s), total=8, elapsed=5.51s
Generated 4 image(s), total=12, elapsed=1.80s
```

Main learning: 720p runs, but it is not real-time on this GPU.

Your steady generation speed was roughly:

```text
4 frames every ~2-3 seconds
```

So about:

```text
1.3-2 generated frames/sec
```

The display can run at 60 FPS, but the model cannot produce new frames fast enough, so the experience feels laggy.

Problems hit and fixes:

```text
CUDA graph capture failed
```

Error path included:

```text
torch/_inductor/cudagraph_trees.py
CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED
cudaErrorStreamCaptureInvalidated
```

Fix: disable CUDA graphs for the compiled transformer.

```python
options={"triton.cudagraphs": False}
```

Also learned that Torch does not allow both:

```python
mode="reduce-overhead"
options={...}
```

at the same time. So the script now uses either `mode` or `options`.

Another learning:

```text
The first seed step is very slow
```

Because it includes first-time compilation/warmup and initial cache setup:

```text
Seeded world in 61.35s
```

After that, generation chunks are much faster.

Input capture:

```text
buttons=[1]  # click
buttons=[68] # D
buttons=[65] # A
```

So keyboard and click input were reaching the model.

Mouse movement showed:

```text
mouse=(0.0, 0.0)
```

Likely because pygame was not grabbing/capturing relative mouse movement. To improve mouse-look, the script should grab the mouse:

```python
pygame.event.set_grab(True)
pygame.mouse.set_visible(False)
```

Hardware conclusion:

```text
720p checkpoint is too heavy for smooth interaction on this 8 GB laptop GPU.
360p checkpoint is the practical interactive path.
720p is usable as a slow preview/offline generation test.
```

The model is not failing anymore; it is just hardware-limited for real-time 720p.



# 

Even if there is enough VRAM, would it still use RAM?


Yes, it would still use system RAM.

Even with plenty of VRAM, Python/PyTorch still need RAM for:

```text
Python process and objects
model metadata/configs
checkpoint loading buffers
Hugging Face cache/file reads
Torch compile graphs
Triton/Inductor generated code
autotuning data
pygame/window buffers
CPU-side frame arrays
OS filesystem cache
```

More VRAM mainly reduces pressure from:

```text
GPU model weights
KV cache
activations/temp tensors
compiled CUDA graph/workspaces
VAE/transformer tensors
```

So with a 16 GB GPU, you would likely see:

```text
less VRAM OOM risk
less need for offloading
more stable compilation
possibly faster generation
```

But system RAM would not drop to zero. It may still look high because Linux/WSL uses free RAM as filesystem cache. That cached RAM is usually reclaimable.

Important distinction:

```text
Using RAM as normal runtime/cache memory: always happens
Using RAM as GPU offload memory: only happens if device_map/offloading/runtime does that
```

In your current 720p Diffusers script, we are mostly putting components on CUDA:

```python
device_map="cuda"
```

So it is not intentionally CPU-offloading model weights. High RAM is mostly Python/Torch/compile/cache overhead, not “the GPU using RAM as VRAM.”



For this workload, VRAM helps up to the point where these all fit comfortably:

```text
model weights
VAE
KV cache / world history
temporary attention tensors
compile/autotune workspaces
CUDA allocator reserve
display/output buffers
```

After that, more VRAM does not make the model much faster by itself. It mainly gives safety margin.

Based on what we saw:

```text
8 GB:
  works for 360p
  720p runs but is tight, slow, and CUDA graphs fail from allocation pressure

12 GB:
  likely much more stable for 720p
  fewer allocation failures
  still not necessarily real-time

16 GB:
  likely the practical comfort point for 720p
  enough headroom for KV cache, VAE, compile, and longer sessions
  extra VRAM should reduce weird failures/fragmentation

24 GB+:
  probably diminishing returns for this specific 1B 720p model
  helps if you increase resolution, batch, context, or run other GPU apps
```

So the rough “enough VRAM” point for the 720p model is probably around **16 GB**. Going from 8 GB to 16 GB should help a lot. Going from 16 GB to 24 GB may help stability/headroom, but probably not transform speed unless the model was previously memory-thrashing or failing.

Performance after that depends more on:

```text
GPU compute throughput
memory bandwidth
Tensor/FP8/BF16 performance
Torch compile quality
model implementation
```

For your earlier comparison: a desktop **RTX 5060 Ti 16 GB** should be a much better target than any 8 GB card for 720p, mostly because it has enough VRAM headroom.


# server

Yes, it is possible.

The basic architecture would be:

```text
GPU server
  loads model once
  keeps world state/KV cache in memory
  exposes HTTP/WebSocket API

Browser/client
  sends controls: W/A/S/D, mouse
  receives generated frames/video stream
  displays them
```

For true interactivity, plain HTTP request/response is not ideal. Better options:

```text
WebSocket:
  client sends controls continuously
  server streams frames back

WebRTC:
  best for low-latency video
  more complex

HTTP polling:
  easiest
  laggier
```

An A40 48 GB would help a lot with VRAM headroom. The model could stay loaded, KV cache can persist, and 720p should be much less fragile than on your laptop GPU. But latency depends on generation speed plus network.

A practical first server version:

```text
FastAPI server
  POST /start
    loads/seeds a new session

  POST /control
    receives current buttons/mouse for a session

  WebSocket /stream/{session_id}
    generates frames and streams JPEG/PNG frames
```

Simpler prototype:

```text
POST /generate
  body: { buttons, mouse, steps }
  returns: mp4 or list of JPEG frames
```

That is not realtime, but it proves remote inference works.

Main design decision: session state.

For one user:

```python
global pipe
global state
```

is fine.

For multiple users:

```text
session_id -> state/KV cache
```

But each active session may consume a lot of VRAM/RAM because the state includes KV cache. On a 48 GB A40 you have room, but not unlimited.

Important constraints:

```text
Load model once, not per request.
Keep generation serialized per session.
Use a worker/background task for generation.
Stream compressed images, not raw numpy arrays.
Use WebSocket if you want live controls.
```

So yes: very doable. The clean path is to build a FastAPI + WebSocket server around either:

```text
test3 360p world_engine runtime
```

or

```text
test4 720p Diffusers ModularPipeline runtime
```

For the A40, I’d test the 720p model first. The 48 GB VRAM should remove most of the memory issues we fought locally.



Implemented `test5-http/`:

- [server.py](/home/fuser/files/overworld-1_5/test5-http/server.py): FastAPI WebSocket server that loads the 720p Diffusers model once, owns the `state`/KV cache, receives controls, generates frames, and streams JPEG frames back.
- [client.py](/home/fuser/files/overworld-1_5/test5-http/client.py): pygame client that captures W/A/S/D, mouse, clicks, Space, Shift, sends controls over WebSocket, and displays frames.
- [README.md](/home/fuser/files/overworld-1_5/test5-http/README.md): run instructions.

I also added dependencies to [requirements.txt](/home/fuser/files/overworld-1_5/requirements.txt):

```txt
fastapi
uvicorn[standard]
websocket-client
```

Run server on the GPU machine:

```bash
uv pip install -r requirements.txt
python test5-http/server.py
```

Run client locally:

```bash
uv pip install pygame websocket-client pillow numpy
WS_URL=ws://SERVER_IP:8000/ws python test5-http/client.py
```

For same machine:

```bash
WS_URL=ws://127.0.0.1:8000/ws python test5-http/client.py
```

I only syntax-checked the files; I did not launch the server/model here.


