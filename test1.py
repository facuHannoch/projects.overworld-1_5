import torch
import shutil
import os
from diffusers.modular_pipelines import ModularPipeline
from diffusers.utils import load_image, export_to_video

num_frames = int(os.getenv("NUM_FRAMES", "30"))

print("Loading pipeline...", flush=True)
pipe = ModularPipeline.from_pretrained(
    "Overworld/Waypoint-1.5-1B", trust_remote_code=True
)
print("Loading components onto GPU...", flush=True)
pipe.load_components(
    device_map="cuda", torch_dtype=torch.bfloat16, trust_remote_code=True
)
print("Applying inference patches...", flush=True)
pipe.transformer.apply_inference_patches()
if shutil.which("cc") or shutil.which("gcc"):
    print("Compiling transformer. First run can take several minutes...", flush=True)
    pipe.transformer.compile(fullgraph=True, mode="reduce-overhead", dynamic=False)
else:
    print("Skipping torch.compile because no C compiler was found.", flush=True)

# Seed the world with an image
print("Loading starter image...", flush=True)
image = load_image("https://huggingface.co/spaces/Overworld/waypoint-1-small/resolve/main/starter_18.png").resize((1024, 512))
print("Generating initial state...", flush=True)
state = pipe(
    image=image,
    prompt="An explorable world",
    button=set(),
    mouse=(0.0, 0.0),
    output_type="pil",
)

# Generate subsequent frames with controller inputs
state.values["image"] = None
frames = []
print(f"Generating {num_frames} frames...", flush=True)
for frame_index in range(num_frames):
    state = pipe(
        state,
        button={87},       # W key (walk forward)
        mouse=(0.0, 0.0),
        output_type="pil",
    )
    frames.extend(state.values["images"])  # list of PIL images
    print(f"Generated frame {frame_index + 1}/{num_frames}", flush=True)

print("Exporting video...", flush=True)
export_to_video(frames, "waypoint-v1-5.mp4", fps=60)
print("Wrote waypoint-v1-5.mp4", flush=True)
