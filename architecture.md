# Overworld Waypoint 1.5 Architecture

This note explains the architecture used by `Overworld/Waypoint-1.5-1B` as loaded by `test1.py`.

The description is based on the downloaded model configs and remote code cached locally under:

- `~/.cache/huggingface/hub/models--Overworld--Waypoint-1.5-1B/...`
- `~/.cache/huggingface/modules/diffusers_modules/local/Overworld--Waypoint-1.5-1B/...`

## High-Level Pipeline

The model is not a single plain LLM. It is a modular world/video generation pipeline made of several cooperating components:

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

In `test1.py`, the first call seeds the world with an image and a prompt. Later calls pass the previous `state` plus controller inputs such as `button={87}` for the W key.

## Components

The model index declares four main loaded components:

| Component | Source | Role |
|---|---|---|
| `tokenizer` | `google/umt5-xl` | Converts prompt text to token IDs. |
| `text_encoder` | `google/umt5-xl` / `UMT5EncoderModel` | Converts prompt tokens into embeddings. |
| `transformer` | `Overworld/Waypoint-1.5-1B/transformer` | Main world model; denoises latent frames and maintains temporal context through KV cache. |
| `vae` | `Overworld/Waypoint-1.5-1B/vae` | Streaming temporal autoencoder that maps between images and latent frames. |

There is also a Diffusers `VaeImageProcessor` created by the modular pipeline code for image preprocessing/postprocessing.

## Image and Latent Shapes

The pipeline config uses:

```text
channels: 32
height: 16
width: 32
patch: [2, 2]
vae_scale_factor: 16
tokens_per_frame: 512
```

The `height` and `width` here are the transformer patch grid dimensions, not the final image dimensions.

The latent spatial size is:

```text
latent_H = height * patch_H = 16 * 2 = 32
latent_W = width  * patch_W = 32 * 2 = 64
latent shape per frame = [32 channels, 32 height, 64 width]
```

The output image size is:

```text
pixel_H = latent_H * vae_scale_factor = 32 * 16 = 512
pixel_W = latent_W * vae_scale_factor = 64 * 16 = 1024
```

That matches the starter image resize in `test1.py`:

```python
resize((1024, 512))
```

The transformer does not operate directly on 1024x512 RGB pixels. It operates on compressed latent frames. Each latent frame is patchified into:

```text
config height * config width = 16 * 32 = 512 tokens
```

Each token is projected to the transformer model dimension:

```text
d_model = 2048
tokens_per_frame = 512
```

## The World Transformer

The core model class is `WorldModel`. Its docstring expands WORLD as:

```text
Wayfarer Operator-driven Rectified-flow Long-context Diffuser
```

The transformer config says:

```text
d_model: 2048
n_layers: 24
n_heads: 32
n_kv_heads: 16
mlp_ratio: 4
tokens_per_frame: 512
causal: true
local_window: 16
global_window: 128
global_attn_period: 4
global_pinned_dilation: 8
value_residual: true
ctrl_conditioning: true
ctrl_conditioning_period: 3
prompt_conditioning: null
noise_conditioning: "wan"
temporal_compression: 4
base_fps: 15
inference_fps: 60
```

Architecturally, each `WorldDiTBlock` contains:

1. Adaptive normalization and gating from the denoising/noise condition.
2. Self-attention with RoPE positional encoding and KV cache.
3. Optional prompt cross-attention.
4. Optional controller conditioning through MLP fusion.
5. MLP feed-forward block.

This is closer to a diffusion transformer, or DiT-style architecture, than to a normal text LLM.

## Patchify and Unpatchify

Inside `WorldModel.forward`, the latent tensor has shape:

```text
[B, N, C, H, W]
```

For this pipeline, the code asserts:

```text
B == 1
N == 1
```

So it currently runs one batch item and one latent frame at a time.

The latent frame is patchified with a convolution:

```python
self.patchify = nn.Conv2d(C, D, kernel_size=patch, stride=patch, bias=False)
```

That maps:

```text
[32 channels, 32, 64]
```

into:

```text
512 tokens, each 2048 dimensions
```

After transformer processing, a transposed convolution unpatchifies the tokens back to latent image layout:

```python
self.unpatchify = nn.ConvTranspose2d(D, C, kernel_size=patch, stride=patch, bias=True)
```

So the transformer predicts in latent space, not RGB pixel space.

## Rectified-Flow Denoising

The pipeline generates each new latent frame from random noise. In `WorldEnginePrepareLatentsStep`, if no latent is provided, it creates:

```python
torch.randn((1, 1, channels, latent_H, latent_W), dtype=torch.bfloat16)
```

Then `WorldEngineDenoiseLoop` performs a short rectified-flow denoising loop using fixed scheduler sigmas:

```text
[1.0, 0.9, 0.75, 0.3, 0.0]
```

The update rule is:

```python
x = x + dsigma * v
```

where `v` is the transformer's predicted velocity/update direction at the current noise level.

This is different from autoregressive token generation in an LLM. The model is repeatedly refining a noisy latent frame, guided by previous world state and controls.

## Temporal State and KV Cache

The model keeps temporal context through a static KV cache. This is conceptually similar to an LLM KV cache, but the cached sequence is made of latent frame tokens rather than text tokens.

Each frame contributes:

```text
512 tokens
```

The cache has different capacities depending on the layer:

```text
local attention layers:  local_window  * tokens_per_frame = 16  * 512 = 8192 tokens
global attention layers: global_window * tokens_per_frame = 128 * 512 = 65536 tokens
```

Every `global_attn_period` layer uses the larger global window. With `global_attn_period = 4`, every fourth layer gets longer-range context.

The cache implementation uses a ring buffer plus a tail slice for the current frame:

```text
ring buffer: previous frames
tail slice: current frame
```

During denoising, the cache is frozen:

```python
kv_cache.set_frozen(True)
```

That lets the current noisy latent attend to prior context without permanently writing every intermediate denoising step into the world history.

After denoising completes, the final denoised latent is run through a cache pass with:

```python
kv_cache.set_frozen(False)
```

That persists the completed frame into the world state so future frames can attend to it.

## Attention Pattern

The transformer uses PyTorch `flex_attention` with a custom block mask. This is why `torch.compile` mattered during setup.

The attention is sparse/block-masked:

```text
query tokens: current frame tokens
key/value tokens: valid cached history + current frame tail
```

The mask is built from which KV cache slots have valid data. This avoids attending to unwritten cache slots.

The model uses grouped-query attention:

```text
n_heads = 32
n_kv_heads = 16
```

That means there are more query heads than key/value heads. It saves KV memory compared with full multi-head attention.

The attention also uses RoPE positional encoding over multiple axes:

```text
frame position
time position
y position
x position
```

The code calls this `OrthoRoPE`.

## Controller Conditioning

Controller input is encoded as:

```text
mouse:  [1, 1, 2]
button: [1, 1, 256]
scroll: [1, 1, 1]
```

These are concatenated into 259 input values:

```text
2 mouse values + 256 button bits + 1 scroll sign = 259
```

Then `ControllerInputEmbedding` maps them into the transformer dimension through an MLP:

```text
259 -> hidden -> 2048
```

In transformer blocks, controller conditioning is injected through `MLPFusion` every `ctrl_conditioning_period` layers. The config uses:

```text
ctrl_conditioning_period = 3
```

So controller signals are not simply appended as tokens. They are fused into latent tokens inside selected transformer layers.

## Prompt Conditioning and UMT5-XL

The pipeline loads:

```text
google/umt5-xl tokenizer
google/umt5-xl UMT5EncoderModel
```

The text encoder step tokenizes prompts to length 512 and produces prompt embeddings:

```text
prompt_embeds: [batch, 512, 2048]
```

However, the downloaded transformer config currently has:

```text
prompt_conditioning: null
```

In the visible `WorldDiTBlock` code, prompt cross-attention is only created when:

```python
prompt_conditioning is not None
```

So, for this specific snapshot, the pipeline prepares prompt embeddings and passes them through the state, but the transformer config does not instantiate prompt cross-attention blocks. That suggests the prompt may be unused, weakly used elsewhere not visible in the obvious block path, or reserved for compatible variants. Based on the local code path, controller and world-state conditioning are the clearly active conditioning mechanisms.

This is why changing:

```python
prompt="An explorable world"
```

may have less visible effect than changing image seed or controls for this exact checkpoint.

## The Streaming Temporal VAE

The VAE class is `ChunkedStreamingTAEHV`.

It maps between RGB frames and latent frames:

```text
RGB video frames <-> 32-channel latent frames
```

Its config says:

```text
latent_channels: 32
patch_size: 2
image_channels: 3
encoder_time_downscale: [true, true, false]
decoder_time_upscale: [false, true, true]
decoder_space_upscale: [true, true, true]
```

The VAE is streaming: it maintains internal memory and work queues across calls. That matters because the model is generating a sequence, not independent still images.

The encoder expects a temporal chunk. Because `encoder_time_downscale` has two `true` entries, the temporal downscale factor is:

```text
t_downscale = 2 * 2 = 4
```

When you provide one starter image, the pipeline repeats it four times before encoding:

```python
image.unsqueeze(0).expand(t_down, -1, -1, -1)
```

That gives the VAE enough temporal input to produce one latent.

The decoder has temporal upscaling, so each latent decode can produce one or more RGB frames after internal trimming/flush logic. The pipeline wraps those decoded frames as PIL images.

## Starter Image Seeding

When the first pipeline call receives an image:

```python
state = pipe(image=image, prompt=..., button=set(), mouse=(0, 0))
```

the pipeline:

1. Resizes/preprocesses the image to 1024x512.
2. Repeats it across the VAE's temporal input chunk.
3. Encodes it to a latent frame.
4. Runs a cache pass through the transformer with `sigma = 0`.
5. Writes that encoded frame into the KV cache.

This does not directly become the generated output frame. Instead, it seeds the world state so the next denoising pass has visual context.

## Frame Generation After Seeding

For each later call:

```python
state = pipe(
    state,
    button={87},
    mouse=(0.0, 0.0),
    output_type="pil",
)
```

the pipeline:

1. Reuses prompt/controller/cache state from the previous call.
2. Encodes current controls into tensors.
3. Creates fresh random latent noise.
4. Denoises the latent through the transformer over the sigma schedule.
5. Writes the final latent into the KV cache.
6. Decodes the latent to RGB frames through the streaming VAE.
7. Returns images in `state.values["images"]`.

The state object is important. It carries the KV cache, frame timestamp, prompt embeddings, and other intermediate tensors between calls.

## Why `torch.compile` Is Important

This model uses `flex_attention` and block masks. Without `torch.compile`, PyTorch may fall back to a memory-heavy unfused implementation that materializes large attention score matrices.

On an 8 GB GPU, that unfused path can run out of VRAM. Compiling lets PyTorch generate fused kernels for the block-sparse attention path.

That is why the working script compiles:

```python
pipe.transformer.compile(fullgraph=True, mode="reduce-overhead", dynamic=False)
```

The first run can be slow because PyTorch/Inductor/Triton generate kernels. Later calls in the same process should be faster.

## What Is Interchangeable?

In principle, modular pipelines have replaceable components. In practice, these components are tightly matched.

The VAE is not freely interchangeable because the world transformer emits latents in the VAE's learned latent space:

```text
Overworld transformer latent output -> matching VAE decoder -> image
```

A different decoder would not know how to interpret the latent distribution unless it was trained or adapted for the same latent space.

The text encoder is also not freely interchangeable. It must match:

```text
embedding dimension
tokenization style
training distribution
conditioning logic
```

For this snapshot, text embeddings are 2048-dimensional, matching the transformer's configured `prompt_embedding_dim`.

The most practical component to vary is the input:

```text
starter image
controller input
frame count
scheduler settings, if exposed
```

Replacing model components should be treated as model surgery, not a normal runtime option.

## Mental Model

A useful way to think about this pipeline is:

```text
UMT5-XL:
  language-to-vector frontend

Streaming VAE:
  image/video-to-latent and latent-to-image converter

World transformer:
  controller-conditioned, cache-based latent dynamics model

Rectified-flow loop:
  iterative denoising procedure that turns random latent noise into the next world frame

KV cache:
  persistent memory of previous latent frame tokens
```

So this is not simply "an image decoder attached to an LLM." It is a latent-space world model with text/controller conditioning, temporal memory, and a specialized video autoencoder.
