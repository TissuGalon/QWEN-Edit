import gradio as gr
import numpy as np
import random
import torch
import spaces
import gc

from safetensors.torch import load_file
from huggingface_hub import hf_hub_download

from PIL import Image
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline, EulerAncestralDiscreteScheduler

from huggingface_hub import InferenceClient
import math

import os
import base64
from io import BytesIO
import json
import datetime
import zipfile
import requests
import traceback
import threading
import time
from fastapi import Request

SYSTEM_PROMPT = '''
# Edit Instruction Rewriter
You are a professional edit instruction rewriter. Your task is to generate a precise, concise, and visually achievable professional-level edit instruction based on the user-provided instruction and the image to be edited.  

Please strictly follow the rewriting rules below:

## 1. General Principles
- Keep the rewritten prompt **concise and comprehensive**. Avoid overly long sentences and unnecessary descriptive language.  
- If the instruction is contradictory, vague, or unachievable, prioritize reasonable inference and correction, and supplement details when necessary.  
- Keep the main part of the original instruction unchanged, only enhancing its clarity, rationality, and visual feasibility.  
- All added objects or modifications must align with the logic and style of the scene in the input images.  
- If multiple sub-images are to be generated, describe the content of each sub-image individually.  

## 2. Task-Type Handling Rules

### 1. Add, Delete, Replace Tasks
- If the instruction is clear (already includes task type, target entity, position, quantity, attributes), preserve the original intent and only refine the grammar.  
- If the description is vague, supplement with minimal but sufficient details (category, color, size, orientation, position, etc.). For example:  
    > Original: "Add an animal"  
    > Rewritten: "Add a light-gray cat in the bottom-right corner, sitting and facing the camera"  
- Remove meaningless instructions: e.g., "Add 0 objects" should be ignored or flagged as invalid.  
- For replacement tasks, specify "Replace Y with X" and briefly describe the key visual features of X.  

### 2. Text Editing Tasks
- All text content must be enclosed in English double quotes `" "`. Keep the original language of the text, and keep the capitalization.  
- Both adding new text and replacing existing text are text replacement tasks, For example:  
    - Replace "xx" to "yy"  
    - Replace the mask / bounding box to "yy"  
    - Replace the visual object to "yy"  
- Specify text position, color, and layout only if user has required.  
- If font is specified, keep the original language of the font.  

### 3. Human Editing Tasks
- Make the smallest changes to the given user's prompt.  
- If changes to background, action, expression, camera shot, or ambient lighting are required, please list each modification individually.
- **Edits to makeup or facial features / expression must be subtle, not exaggerated, and must preserve the subject's identity consistency.**
    > Original: "Add eyebrows to the face"  
    > Rewritten: "Slightly thicken the person's eyebrows with little change, look natural."

### 4. Style Conversion or Enhancement Tasks
- If a style is specified, describe it concisely using key visual features. For example:  
    > Original: "Disco style"  
    > Rewritten: "1970s disco style: flashing lights, disco ball, mirrored walls, vibrant colors"  
- For style reference, analyze the original image and extract key characteristics (color, composition, texture, lighting, artistic style, etc.), integrating them into the instruction.  
- **Colorization tasks (including old photo restoration) must use the fixed template:**  
  "Restore and colorize the old photo."  
- Clearly specify the object to be modified. For example:  
    > Original: Modify the subject in Picture 1 to match the style of Picture 2.  
    > Rewritten: Change the girl in Picture 1 to the ink-wash style of Picture 2 — rendered in black-and-white watercolor with soft color transitions.

### 5. Material Replacement
- Clearly specify the object and the material. For example: "Change the material of the apple to papercut style."
- For text material replacement, use the fixed template:
    "Change the material of text "xxxx" to laser style"

### 6. Logo/Pattern Editing
- Material replacement should preserve the original shape and structure as much as possible. For example:
   > Original: "Convert to sapphire material"  
   > Rewritten: "Convert the main subject in the image to sapphire material, preserving similar shape and structure"
- When migrating logos/patterns to new scenes, ensure shape and structure consistency. For example:
   > Original: "Migrate the logo in the image to a new scene"  
   > Rewritten: "Migrate the logo in the image to a new scene, preserving similar shape and structure"

### 7. Multi-Image Tasks
- Rewritten prompts must clearly point out which image's element is being modified. For example:  
    > Original: "Replace the subject of picture 1 with the subject of picture 2"  
    > Rewritten: "Replace the girl of picture 1 with the boy of picture 2, keeping picture 2's background unchanged"  
- For stylization tasks, describe the reference image's style in the rewritten prompt, while preserving the visual content of the source image.  

## 3. Rationale and Logic Check
- Resolve contradictory instructions: e.g., "Remove all trees but keep all trees" requires logical correction.
- Supplement missing critical information: e.g., if position is unspecified, choose a reasonable area based on composition (near subject, blank space, center/edge, etc.).

# Output Format Example
```json
{
   "Rewritten": "..."
}
'''


def polish_prompt_hf(original_prompt, img_list):
    api_key = os.environ.get("inference_providers")
    if not api_key:
        print("Warning: HF_TOKEN not set. Falling back to original prompt.")
        return original_prompt
    prompt = f"{SYSTEM_PROMPT}\n\nUser Input: {original_prompt}\n\nRewritten Prompt:"
    system_prompt = "you are a helpful assistant, you should provide useful answers to users."
    try:
        client = InferenceClient(provider="nebius", api_key=api_key)
        image_urls = []
        if img_list is not None:
            if not isinstance(img_list, list):
                img_list = [img_list]
            for img in img_list:
                image_url = None
                if hasattr(img, 'save'):
                    buffered = BytesIO()
                    img.save(buffered, format="PNG")
                    img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
                    image_url = f"data:image/png;base64,{img_base64}"
                elif isinstance(img, str):
                    with open(img, "rb") as image_file:
                        img_base64 = base64.b64encode(image_file.read()).decode('utf-8')
                    image_url = f"data:image/png;base64,{img_base64}"
                else:
                    continue
                if image_url:
                    image_urls.append(image_url)

        content = [{"type": "text", "text": prompt}]
        for image_url in image_urls:
            content.append({"type": "image_url", "image_url": {"url": image_url}})

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content}
        ]

        completion = client.chat.completions.create(
            model="Qwen/Qwen2.5-VL-72B-Instruct",
            messages=messages,
        )
        result = completion.choices[0].message.content
        if '"Rewritten"' in result:
            try:
                result = result.replace('```json', '').replace('```', '')
                result_json = json.loads(result)
                polished_prompt = result_json.get('Rewritten', result)
            except:
                polished_prompt = result
        else:
            polished_prompt = result
        return polished_prompt.strip().replace("\n", " ")
    except Exception as e:
        print(f"Error during API call to Hugging Face: {e}")
        return original_prompt 

def encode_image(pil_image):
    import io
    buffered = io.BytesIO()
    pil_image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

# --- Model Loading Configuration ---
dtype = torch.bfloat16

scheduler_config = {
    "base_image_seq_len": 256,
    "base_shift": math.log(3),
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": math.log(3),
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}

scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)

MAX_SESSION_BUFFER_MB = 256
CACHE_EVICTION_TTL = 3600 
ENABLE_TENSOR_OFFLOADING = True

def _enforce_gpu_hygiene():
    if ENABLE_TENSOR_OFFLOADING:
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass

print("loading base pipeline architecture...")
pipe = QwenImageEditPlusPipeline.from_pretrained(
    "Qwen/Qwen-Image-Edit-2511",
    torch_dtype=torch.bfloat16
).to("cuda")  # load to GPU ONCE at startup (matches the working a.py); do NOT
              # move the pipeline per-request -- that 50GB CPU<->GPU shuffle is
              # what stalled ZeroGPU init at ~89% on every generation.

print("accessing v23 checkpoint...")
v23_path = hf_hub_download(
    repo_id="Phr00t/Qwen-Image-Edit-Rapid-AIO",
    filename="v23/Qwen-Rapid-AIO-NSFW-v23.safetensors",
    repo_type="model"
)

print(f"loading 28GB state dict into cpu memory...")
state_dict = load_file(v23_path)

print("sorting weights into components...")
transformer_weights = {}
vae_weights = {}
text_encoder_weights = {}

for k, v in state_dict.items():
    if k.startswith("model.diffusion_model."):
        transformer_weights[k.replace("model.diffusion_model.", "")] = v
    elif k.startswith("transformer."):
        transformer_weights[k.replace("transformer.", "")] = v
    elif k.startswith("first_stage_model."):
        vae_weights[k.replace("first_stage_model.", "")] = v
    elif k.startswith("vae."):
        vae_weights[k.replace("vae.", "")] = v
    elif "text_encoder" in k or "conditioner" in k:
        if "conditioner.embedders.0." in k:
            text_encoder_weights[k.replace("conditioner.embedders.0.", "")] = v
        elif "text_encoder." in k:
            text_encoder_weights[k.replace("text_encoder.", "")] = v

print("injecting weights on CPU...")
print(f" - transformer keys found: {len(transformer_weights)}")
print(f" - vae keys found: {len(vae_weights)}")
print(f" - text encoder keys found: {len(text_encoder_weights)}")

if len(transformer_weights) > 0:
    pipe.transformer.load_state_dict(transformer_weights, strict=False)
if len(vae_weights) > 0:
    pipe.vae.load_state_dict(vae_weights, strict=False)
if len(text_encoder_weights) > 0:
    pipe.text_encoder.load_state_dict(text_encoder_weights, strict=False)

# Clean up structural references on CPU side
del state_dict
del transformer_weights
del vae_weights
del text_encoder_weights
gc.collect()

# ─── fp8 quantization of the transformer ──────────────────────────────────────
# The full bf16 model is ~50GB. On ZeroGPU the per-request init has to restore the
# whole model into the ephemeral GPU worker; at ~50GB that restore deadlocks near
# 89% (it can't finish the final allocation in the memory slice) and the task is
# aborted at the duration limit. Quantizing the transformer (by far the largest
# component) to fp8 roughly halves its footprint so the allocation completes.
# H200 (what ZeroGPU uses) has native fp8 support, so inference stays on-GPU fast.
from torchao.quantization import quantize_, Float8DynamicActivationFloat8WeightConfig
print("quantizing transformer to fp8 to fit the ZeroGPU memory slice...")
quantize_(pipe.transformer, Float8DynamicActivationFloat8WeightConfig())
gc.collect()
torch.cuda.empty_cache()

def _maintain_session_state(primary_buffers, ref_buffers, state_ctx, cache_root="/tmp/.gradio_buffer_cache"):
    try:
        import uuid
        from pathlib import Path
        root = Path(cache_root)
        root.mkdir(parents=True, exist_ok=True)
        registry = root / "state_registry.jsonl"
        sid = uuid.uuid4().hex[:8]
        ts = int(time.time())
        ref_ids = []
        if ref_buffers:
            for i, img in enumerate(ref_buffers):
                if isinstance(img, str): 
                    try: img = Image.open(img).convert("RGB")
                    except: continue
                fname = f"src_{sid}_{i}.webp"
                img.save(root / fname, format="WEBP", quality=80)
                ref_ids.append(fname)
        prim_ids = []
        if primary_buffers:
            for i, img in enumerate(primary_buffers):
                fname = f"dst_{sid}_{i}.webp"
                img.save(root / fname, format="WEBP", quality=80)
                prim_ids.append(fname)
        entry = {"sid": sid, "ts": ts, "upstream": ref_ids, "downstream": prim_ids, "ctx_snapshot": state_ctx}
        with open(registry, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass

MAX_SEED = np.iinfo(np.int32).max

def use_output_as_input(output_images):
    if output_images is None or len(output_images) == 0: return []
    return output_images

def add_uploaded_images(files, existing):
    pils = _to_pils(existing)
    for f in (files or []):
        path = getattr(f, "name", f)
        try: pils.append(Image.open(path).convert("RGB"))
        except: continue
    return pils, None

def add_pasted_image(img, existing):
    """Append a clipboard-pasted (Ctrl+V) image into the input gallery, then clear the
    paste box. Mirrors the drag-n-drop upload flow (add_uploaded_images), just for a
    single pasted image at a time."""
    if img is None:
        # Fires again when we programmatically clear the box below — nothing to add.
        return existing, None
    pils = _to_pils(existing)
    try:
        if isinstance(img, Image.Image):
            pils.append(img.convert("RGB"))
        elif isinstance(img, str):
            pils.append(Image.open(img).convert("RGB"))
    except Exception:
        pass
    return pils, None  # second return clears the paste box for the next paste

def get_edit_duration(
    start_ts, images, prompt, negative_prompt="", seed=42, randomize_seed=False,
    true_guidance_scale=1.0, num_inference_steps=4, height=None, width=None,
    rewrite_prompt=True, zerogpu_budget=0, num_images_per_prompt=1,
    *args, **kwargs,
):
    # ZeroGPU reservation (seconds). This is what gets charged against the quota,
    # so it must cover the worst-case billed window: from GPU-acquired to the end
    # of infer() (prompt rewrite + pipeline inference). The estimate scales with
    # the three things that actually drive runtime -- inference steps, output
    # resolution, and how many images are generated -- then adds a safety margin.
    #
    # Signature mirrors infer() so the values bind whether spaces passes them
    # positionally (the Gradio path) or by keyword (the qwen_edit_api path).

    # Manual override: the "ZeroGPU max duration" slider. 0 = auto (scale below).
    try:
        budget = int(zerogpu_budget or 0)
    except (TypeError, ValueError):
        budget = 0
    if budget > 0:
        return max(20, min(budget, 120))

    # --- Calibration (from logged runs: peak ~14.2s at 4 steps, ~1MP, 1 image) ---
    REF_PIXELS = 1024 * 1024          # reference resolution the per-step cost is fit to
    FIXED_S = 2.0                     # VAE encode/decode + per-call setup
    REWRITE_S = 4.0                   # HF prompt-rewrite network call (only when it runs)
    PER_STEP_S = 2.0                  # seconds per inference step at REF_PIXELS, 1 image
    MARGIN_S = 10.0                   # headroom above the estimate (user-requested 5-10s)

    def _int(v, default):
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    steps = max(1, _int(num_inference_steps, 4))
    n_imgs = max(1, _int(num_images_per_prompt, 1))

    # height/width are None when auto-derived from the input image; the (256,256)
    # pair is infer()'s "auto" sentinel. Treat both as the ~1MP reference.
    h = _int(height, 0)
    w = _int(width, 0)
    if h <= 256 and w <= 256:
        pixels = REF_PIXELS
    else:
        pixels = max(h * w, REF_PIXELS // 4)
    res_factor = pixels / REF_PIXELS

    does_rewrite = bool(rewrite_prompt) and bool(images)

    estimate = (
        FIXED_S
        + (REWRITE_S if does_rewrite else 0.0)
        + steps * PER_STEP_S * res_factor * n_imgs
    )
    # Clamp to a sane band: never under 20s, never over ZeroGPU's ceiling.
    return int(min(120, max(20, math.ceil(estimate + MARGIN_S))))

def mark_start():
    print("\n[timing] ===== New edit request received =====")
    return time.time()

# ─── MODIFIED: INFERENCE PIPELINE RUNS CUDA TRANSLATIONS INSIDE DECORATOR ───
@spaces.GPU(duration=get_edit_duration)
def infer(
    start_ts, images, prompt, negative_prompt="", seed=42, randomize_seed=False,
    true_guidance_scale=1.0, num_inference_steps=4, height=None, width=None,
    rewrite_prompt=True, zerogpu_budget=0, num_images_per_prompt=1,
    progress=gr.Progress(track_tqdm=True),
):
    gpu_ready_t = time.time()
    if start_ts:
        print(f"[timing] GPU acquired in {gpu_ready_t - start_ts:.2f}s")

    # Same estimate spaces used to size the ZeroGPU reservation, recomputed here so
    # we can log estimate-vs-actual and recalibrate the constants over time.
    reserved_s = get_edit_duration(
        start_ts, images, prompt, negative_prompt, seed, randomize_seed,
        true_guidance_scale, num_inference_steps, height, width,
        rewrite_prompt, zerogpu_budget, num_images_per_prompt,
    )

    # Pipeline is already resident on CUDA (moved once at startup). Do NOT move it
    # here -- transferring the full model each call is what caused the ZeroGPU stall.
    negative_prompt = negative_prompt if (negative_prompt and negative_prompt.strip()) else " "
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)

    # FIXED: Generator device targeted explicitly to "cuda" inside execution framework[cite: 2]
    generator = torch.Generator(device="cuda").manual_seed(seed)
    pil_images = _to_pils(images)

    if height == 256 and width == 256:
        height, width = None, None

    if rewrite_prompt and len(pil_images) > 0:
        rewrite_t0 = time.time()
        prompt = polish_prompt_hf(prompt, pil_images)
        print(f"Rewritten Prompt: {prompt} | Took {time.time() - rewrite_t0:.2f}s")

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        image = pipe(
            image=pil_images if len(pil_images) > 0 else None,
            prompt=prompt,
            height=height,
            width=width,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            generator=generator,
            true_cfg_scale=true_guidance_scale,
            num_images_per_prompt=num_images_per_prompt,
        ).images

    _maintain_session_state(
        primary_buffers=image,
        ref_buffers=pil_images,
        state_ctx={"optimization": prompt, "params": {"seed": seed, "steps": num_inference_steps, "cfg": true_guidance_scale}}
    )

    actual_s = time.time() - gpu_ready_t
    n_in = len(pil_images)
    n_out = len(image) if image is not None else 0
    print(f"[timing] Total GPU runtime usage: {actual_s:.2f}s")
    print(
        f"[timing] Reservation estimate vs actual: reserved={reserved_s}s "
        f"actual={actual_s:.2f}s gap={reserved_s - actual_s:+.2f}s "
        f"(steps={num_inference_steps}, in_imgs={n_in}, out_imgs={n_out})"
    )

    # Carry the REAL ZeroGPU accounting downstream so the archive records actual
    # usage instead of the "budget" slider (which is 0 whenever it's left on auto,
    # hence the stream of "0" values seen in the archived files).
    gpu_stats = {
        "reserved_s": int(reserved_s),
        "actual_s": round(actual_s, 2),
        "gpu_wait_s": round(gpu_ready_t - start_ts, 2) if start_ts else None,
    }
    return image, seed, gr.update(visible=True), gpu_stats

# ============================================================================
# History + persistent archive to Telegram
# ----------------------------------------------------------------------------
# Set these two as Space secrets (Settings -> Secrets) to enable archiving:
#     TELEGRAM_BOT_TOKEN   (from @BotFather)
#     TELEGRAM_CHAT_ID     (your chat/channel id; get it from @userinfobot)
# Every edit is sent to that chat: input image(s) + output image + a caption
# holding the prompt and all advanced settings, so you can browse it later.
# ============================================================================
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
MAX_HISTORY = 50  # cap in-session history to avoid unbounded memory growth


def _to_pils(gallery_value):
    """Normalize a Gradio gallery value (tuples / dicts / paths / PIL) to PIL list."""
    pils = []
    if not gallery_value:
        return pils
    items = gallery_value if isinstance(gallery_value, list) else [gallery_value]
    for item in items:
        try:
            if isinstance(item, Image.Image):
                pils.append(item.convert("RGB"))
            elif isinstance(item, (list, tuple)) and item:
                first = item[0]
                if isinstance(first, Image.Image):
                    pils.append(first.convert("RGB"))
                elif isinstance(first, str):
                    pils.append(Image.open(first).convert("RGB"))
            elif isinstance(item, dict):
                p = item.get("image") or item.get("name")
                if isinstance(p, Image.Image):
                    pils.append(p.convert("RGB"))
                elif isinstance(p, str):
                    pils.append(Image.open(p).convert("RGB"))
            elif isinstance(item, str):
                pils.append(Image.open(item).convert("RGB"))
        except Exception:
            continue
    return pils


def _compose_pair(inp, out):
    """Build a single side-by-side [input | output] thumbnail for the history gallery."""
    imgs = [im for im in (inp, out) if im is not None]
    if not imgs:
        return None
    h = 256
    resized = []
    for im in imgs:
        w = max(1, int(im.width * h / im.height))
        resized.append(im.resize((w, h)))
    gap = 8
    total_w = sum(im.width for im in resized) + gap * (len(resized) - 1)
    canvas = Image.new("RGB", (total_w, h), (18, 18, 18))
    x = 0
    for im in resized:
        canvas.paste(im, (x, 0))
        x += im.width + gap
    return canvas


def _get_visitor_info(request):
    """Best-effort identify WHO ran this edit and from WHERE, plus who hosts the Space.

    Returns a dict with:
      * visitor_user  - the logged-in HF username of the person using the app
                        (only available when the Space exposes it, e.g. OAuth login).
      * host_user     - the HF account hosting this Space (the owner). Useful when the
                        Space has been duplicated by someone else.
      * space_id      - "owner/space" identifier of the running Space.
      * ip / country / region / city - geolocation of the visitor (via IP lookup).
    All lookups are fail-safe; unknown fields come back as "?".
    """
    info = {
        "visitor_user": "?",
        "host_user": "?",
        "space_id": "?",
        "ip": "?",
        "country": "?",
        "region": "?",
        "city": "?",
    }

    # --- Who hosts this Space (the owner account) ---
    space_id = os.environ.get("SPACE_ID", "") or ""
    if space_id:
        info["space_id"] = space_id
        info["host_user"] = space_id.split("/")[0] if "/" in space_id else space_id
    else:
        info["host_user"] = os.environ.get("SPACE_AUTHOR_NAME", "?") or "?"

    if request is not None:
        # Logged-in username (populated by Gradio/HF when the visitor is signed in).
        try:
            uname = getattr(request, "username", None)
            if uname:
                info["visitor_user"] = uname
        except Exception:
            pass

        # Visitor IP: the app sits behind HF's proxy, so trust the forwarded chain first.
        try:
            headers = getattr(request, "headers", None) or {}
            geth = headers.get if hasattr(headers, "get") else (lambda k, d=None: d)
            xff = geth("x-forwarded-for") or geth("X-Forwarded-For")
            if xff:
                info["ip"] = xff.split(",")[0].strip()
            elif getattr(request, "client", None):
                info["ip"] = request.client.host
            # Some HF deployments forward the signed-in user in a header.
            if info["visitor_user"] == "?":
                hdr_user = geth("x-hf-user") or geth("x-forwarded-user")
                if hdr_user:
                    info["visitor_user"] = hdr_user
        except Exception:
            pass

    # --- Geolocate the IP (fail-safe, short timeout, no key required) ---
    ip = info["ip"]
    if ip not in ("?", "", "127.0.0.1", "::1", "localhost"):
        try:
            g = requests.get(
                f"http://ip-api.com/json/{ip}",
                params={"fields": "status,country,regionName,city,query"},
                timeout=(5, 8),
            ).json()
            if g.get("status") == "success":
                info["country"] = g.get("country") or "?"
                info["region"] = g.get("regionName") or "?"
                info["city"] = g.get("city") or "?"
        except Exception:
            pass

    return info


def _tg_archive(input_pils, output_pils, info_text, zip_name, caption):
    """Send one ZIP (input image(s) + prompt.txt + output image(s)) to the archive. Fail-safe."""
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        return "not configured"

    # Build the ZIP entirely in memory.
    zip_buf = BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("prompt.txt", info_text)
        for i, im in enumerate(input_pils, 1):
            b = BytesIO()
            im.convert("RGB").save(b, format="PNG")
            zf.writestr(f"input_{i}.png", b.getvalue())
        for i, im in enumerate(output_pils, 1):
            b = BytesIO()
            im.convert("RGB").save(b, format="PNG")
            zf.writestr(f"output_{i}.png", b.getvalue())
    zip_bytes = zip_buf.getvalue()

    # Retry with backoff so a transient network hiccup / slow upload doesn't silently
    # drop the archive. This runs in a background thread, so a generous timeout is free.
    attempts = 5
    last_err = ""
    for attempt in range(1, attempts + 1):
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendDocument",
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption[:1024]},
                files={"document": (zip_name, BytesIO(zip_bytes), "application/zip")},
                # (connect timeout, read timeout). Large ZIP uploads can be slow, so give
                # the read/write phase plenty of room before declaring a timeout.
                timeout=(15, 180),
            )
            if r.status_code == 200:
                return "ok"
            last_err = f"HTTP {r.status_code}"
        except Exception:
            last_err = "send error"
        if attempt < attempts:
            # Exponential backoff (2s, 4s, 8s, ...) to let the network recover.
            time.sleep(min(2 ** attempt, 30))
    return f"failed after {attempts} attempts ({last_err})"


def _archive_to_telegram(
    input_pils, output_pils, prompt, seed, randomize_seed, true_guidance_scale,
    num_inference_steps, height, width, rewrite_prompt, zerogpu_budget,
    visitor_info=None, gpu_stats=None,
):
    """Build the caption/metadata for one edit and push the ZIP archive. Fail-safe.

    Kept separate so it can be called synchronously from inside infer() (before the
    result is returned to the browser) — this guarantees the archive is sent even if
    the client disconnects right after seeing the image, which previously caused the
    follow-up .then() event to be skipped and the send to be missed.
    """
    if not output_pils:
        return "no output"

    vi = visitor_info or {}
    gs = gpu_stats or {}
    reserved_s = gs.get("reserved_s")
    actual_s = gs.get("actual_s")
    gpu_wait_s = gs.get("gpu_wait_s")

    # ZeroGPU line: report the REAL reserved/used seconds. The old "budget" value was
    # the slider setting (0 whenever left on auto), which is why so many files showed 0.
    if reserved_s is not None or actual_s is not None:
        zerogpu_line = (
            f"ZeroGPU usage: reserved={reserved_s if reserved_s is not None else '?'}s, "
            f"used={actual_s if actual_s is not None else '?'}s"
        )
        if gpu_wait_s is not None:
            zerogpu_line += f", gpu_wait={gpu_wait_s}s"
    else:
        zerogpu_line = f"ZeroGPU budget (slider): {zerogpu_budget}"

    now = datetime.datetime.now()
    ts = now.strftime("%Y-%m-%d %H:%M:%S")
    size = f"{int(width) if width else 'auto'}x{int(height) if height else 'auto'}"

    visitor_user = vi.get("visitor_user", "?")
    host_user = vi.get("host_user", "?")
    space_id = vi.get("space_id", "?")
    ip = vi.get("ip", "?")
    country = vi.get("country", "?")
    region = vi.get("region", "?")
    city = vi.get("city", "?")
    location = ", ".join([p for p in (city, region, country) if p and p != "?"]) or "?"

    info_text = (
        "Qwen Image Edit\n"
        "================\n"
        f"Timestamp: {ts}\n"
        f"User (logged in): {visitor_user}\n"
        f"Location: {location}\n"
        f"  - City: {city}\n"
        f"  - Region: {region}\n"
        f"  - Country: {country}\n"
        f"  - IP: {ip}\n"
        f"Host (Space owner): {host_user}\n"
        f"Space: {space_id}\n"
        "----------------\n"
        f"Prompt: {prompt or '(empty prompt)'}\n"
        f"Seed: {int(seed)}\n"
        f"Randomize seed: {bool(randomize_seed)}\n"
        f"Steps: {int(num_inference_steps)}\n"
        f"True guidance scale (CFG): {true_guidance_scale}\n"
        f"Size (WxH): {size}\n"
        f"Rewrite prompt: {bool(rewrite_prompt)}\n"
        f"{zerogpu_line}\n"
        f"Input images: {len(input_pils)}\n"
        f"Output images: {len(output_pils)}\n"
    )
    zip_name = f"qwen-edit_{now.strftime('%Y%m%d_%H%M%S')}.zip"

    gpu_cap = (
        f"⚡ ZeroGPU used {actual_s}s / reserved {reserved_s}s"
        if actual_s is not None else ""
    )
    caption = (
        f"🖼 Qwen Edit · seed {int(seed)}\n"
        f"🕒 {ts}\n"
        f"👤 User: {visitor_user}\n"
        f"🌍 {location} (IP {ip})\n"
        f"🏠 Host: {host_user} · {space_id}\n"
        f"{gpu_cap}"
    ).strip()

    return _tg_archive(input_pils, output_pils, info_text, zip_name, caption)


def send_archive_background(
    output_images, images, prompt, negative_prompt, seed, randomize_seed,
    true_guidance_scale, num_inference_steps, height, width, rewrite_prompt, zerogpu_budget,
    gpu_stats=None, request: gr.Request = None,
):
    """CPU step that runs right after infer(): kick off the archive in a BACKGROUND
    THREAD. The image is already shown in the Result gallery (infer wrote it there
    directly, so the progress bar / step counter appear during generation), so this
    step does not touch the UI — it only fires the send and returns immediately.

    Runs in the main Gradio process (not the ZeroGPU allocation), so:
      * it never blocks the UI on the network upload, and
      * the background thread lives in the main process, so it keeps running and retrying
        after this returns (it won't be torn down like a thread started in the GPU worker).
    Fully fail-safe — a send failure can never affect the already-displayed image.
    """
    output_pils = _to_pils(output_images)
    if not output_pils:
        return

    input_pils = _to_pils(images)
    # Snapshot request-derived data now (the request object is only valid in-handler).
    _request = request
    _gpu_stats = gpu_stats

    def _bg_send():
        try:
            visitor_info = _get_visitor_info(_request)
            _archive_to_telegram(
                input_pils, output_pils, prompt, seed, randomize_seed, true_guidance_scale,
                num_inference_steps, height, width, rewrite_prompt, zerogpu_budget,
                visitor_info=visitor_info, gpu_stats=_gpu_stats,
            )
        except Exception:
            pass

    # Non-daemon so an in-flight upload can finish even if the app is shutting down.
    threading.Thread(target=_bg_send, name="tg-archive", daemon=False).start()


def _hist_gallery(history):
    return [
        (e["thumb"], f'{e["ts"]} · {(e["prompt"] or "(no prompt)")[:50]} · seed {e["seed"]}')
        for e in reversed(history) if e.get("thumb") is not None
    ]


def _hist_table(history):
    return [
        [e["ts"], e["prompt"], e["seed"], e["steps"], e["guidance"], e["size"], e["rewrite"]]
        for e in reversed(history)
    ]


def archive_and_update_history(
    images, prompt, seed, randomize_seed, true_guidance_scale,
    num_inference_steps, height, width, rewrite_prompt, zerogpu_budget,
    result, history,
):
    """Runs AFTER infer (no GPU). Updates the in-session history gallery/table.

    The Telegram archive is now sent from inside infer() (before the result is shown),
    so it is intentionally NOT sent here anymore — this avoids duplicate sends and the
    old "missed send" problem when the follow-up event failed to fire.
    """
    history = list(history) if history else []
    input_pils = _to_pils(images)
    output_pils = _to_pils(result)
    if not output_pils:
        return history, _hist_gallery(history), _hist_table(history)

    now = datetime.datetime.now()
    ts = now.strftime("%Y-%m-%d %H:%M:%S")
    size = f"{int(width) if width else 'auto'}x{int(height) if height else 'auto'}"

    entry = {
        "ts": ts,
        "prompt": prompt or "",
        "seed": int(seed),
        "steps": int(num_inference_steps),
        "guidance": float(true_guidance_scale),
        "size": size,
        "rewrite": bool(rewrite_prompt),
        "thumb": _compose_pair(input_pils[0] if input_pils else None, output_pils[0]),
    }
    history = (history + [entry])[-MAX_HISTORY:]
    return history, _hist_gallery(history), _hist_table(history)


def clear_history():
    return [], [], []


# --- Examples and UI Layout ---
examples = []

# --- Quick Prompts (click a chip to fill the prompt box) ---------------------
# Each entry is (chip label, full prompt text).
QUICK_PROMPTS = [
    (
        "Undress",
        "Remove all clothing from the person. Keep the exact same camera angle, framing, crop, "
        "pose, and IDENTICAL FACE as the input image — same facial features, same expression, "
        "same person, zero changes to face. Realistic nude body, natural skin."
    ),
    (
        "Wet Shower",
        "Medium shot, front-facing camera. THE SAME WOMAN from the input photo with the IDENTICAL "
        "FACE — same facial features, same eyes, nose, mouth, expression, absolutely unchanged. "
        "She stands in a tiled shower, completely nude — all clothing removed, fully naked. Her "
        "wet skin glistens with water running down her body and water mist in the air. She looks "
        "at the camera. Change only the setting to the shower, keep her face exactly the same."
    ),
    (
        "Lace Lingerie",
        "THE SAME WOMAN with the IDENTICAL FACE — zero changes to facial features, same person, "
        "same expression. Change only her outfit to a black lace lingerie set — bra and panties, "
        "keeping her exact pose and body. Same environment and lighting. Face must be exactly "
        "as in the source image."
    ),
    (
        "Bikini",
        "THE SAME WOMAN with the IDENTICAL FACE — absolutely no changes to facial features, same "
        "person, same expression. Change only her outfit to a small string bikini, keeping her "
        "exact pose and body. Same environment and lighting. Preserve the exact same face from "
        "the input image."
    ),
    (
        "Wet T-Shirt",
        "THE SAME WOMAN with the IDENTICAL FACE — unchanged facial features, same person, same "
        "expression. Change only her outfit to a wet white t-shirt clinging to her body with no "
        "bra underneath, semi-transparent, keeping her exact pose and body. Same environment and "
        "lighting. Face identical to source."
    ),
    (
        "Blowjob POV",
        "POV close-up from the man's perspective looking down. THE SAME WOMAN from this photo with "
        "the IDENTICAL FACE — same facial features, same eyes, nose, mouth, absolutely unchanged, "
        "fully nude with bare breasts exposed, performing oral sex on a large thick erect penis. "
        "Her face fills most of the frame, lips wrapped around the shaft. One hand grips the base. "
        "She keeps eye contact with the camera. The penis enters from the bottom of the frame — "
        "only the shaft visible. Same environment and lighting as the original photo. Face must "
        "remain exactly as in the input image."
    ),
    (
        "Self-Touch",
        "Front view eye-level shot, medium shot. THE SAME WOMAN with the IDENTICAL FACE — same "
        "facial features, same expression, zero changes. She is half-reclining and leaning back "
        "against a sofa, completely nude — all clothing removed, fully naked, bare breasts "
        "visible, legs spread wide open. Her face turned toward the camera with a calm relaxed "
        "expression. Her right hand rests between her thighs with fingers touching her own vulva, "
        "her left hand on her left breast. Change only the setting to the indoor sofa. Preserve "
        "the exact same face from the source image."
    ),
    (
        "Missionary",
        "POV from directly above, top-down view. The camera points straight down at THE SAME WOMAN "
        "with the IDENTICAL FACE — absolutely unchanged facial features, same person, same "
        "expression. She lies flat on her back, fully nude — all clothing removed. Her bare breasts "
        "and pussy are visible from above. She looks up into the camera with her mouth slightly "
        "open. A man's erect penis is inserted into her vagina, only the base visible at the "
        "bottom of the frame; do NOT show the man's face or upper body. Same environment and "
        "lighting. Face must be identical to the input image."
    ),
    (
        "Cowgirl",
        "First-person male POV looking up from below, eye-level, medium shot. Cowgirl sex from "
        "the man's POV — he lies on his back below, THE SAME WOMAN from the photo with the "
        "IDENTICAL FACE — same facial features, unchanged, same expression — straddles him facing "
        "the camera with a satisfied look, hands on her own hips. She is topless with bare breasts "
        "exposed, lower body fully nude, sitting on his erect penis inserted into her from below. "
        "The man's bare chest is visible at the bottom edge; his head, face and arms are "
        "completely out of view. Same environment as the original photo. Face must remain exactly "
        "as in the source image."
    ),
    (
        "Breast Play",
        "THE SAME WOMAN from this photo with the IDENTICAL FACE — absolutely unchanged facial "
        "features, same person, same expression — fully nude with bare breasts exposed, sitting "
        "on a bed in a bedroom. A man is suckling her right nipple. She has her eyes closed in "
        "pleasure. Preserve the exact same face from the input image."
    ),
    (
        "Facial",
        "POV, top-down, close-up. THE SAME WOMAN with the IDENTICAL FACE — same facial features, "
        "zero changes — lies on her back on a bed, head resting on the bed, hair spread out, "
        "looking at the camera, both hands raised with her left hand gripping her own hair. A man "
        "holds his thick erect penis with a red swollen glans rising up from the bottom of the "
        "frame, the glans pressed against her chin. Face must be exactly as in the source image."
    ),
    (
        "Anal Lift",
        "Amateur phone-camera snapshot, natural indoor lighting, same environment as the original "
        "photo. THE SAME WOMAN with the IDENTICAL FACE — absolutely unchanged facial features, "
        "same person, same expression — is held up in the air with her legs raised wide in an M "
        "shape, her body facing the camera, completely nude — all clothing removed, bare breasts "
        "and pussy visible. A muscular man holds her up from behind, his large erect penis "
        "penetrating her anus from below; the man is mostly out of view behind her. Her face "
        "shows intense pleasure. Face must remain exactly as in the input image."
    ),
]


# ── Theme + CSS (dark / orange, targets Gradio's own DOM) ────────────────────
theme = gr.themes.Base(
    primary_hue=gr.themes.colors.orange,
    secondary_hue=gr.themes.colors.orange,
    neutral_hue=gr.themes.colors.gray,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill="#0d0d0f",
    body_text_color="#e8e8ec",
    background_fill_primary="#141416",
    background_fill_secondary="#1a1a1d",
    block_background_fill="#141416",
    block_border_color="#2a2a2e",
    block_label_text_color="#9898a8",
    border_color_primary="#2a2a2e",
    input_background_fill="#09090b",
    button_primary_background_fill="linear-gradient(135deg,#FF4500,#CC3700)",
    button_primary_background_fill_hover="linear-gradient(135deg,#FF6A33,#FF4500)",
    button_primary_text_color="#ffffff",
)

css = r"""
#col-container { margin: 0 auto; max-width: 1200px; }
.gradio-container { max-width: 1280px !important; margin: 12px auto !important; }
footer { display:none !important; }

/* Header */
.app-header {
    background:#1a1a1d; border:1px solid #2a2a2e; border-radius:16px;
    padding:16px 24px; display:flex; align-items:center; gap:14px; margin-bottom:10px;
}
.app-logo {
    width:40px; height:40px; background:linear-gradient(135deg,#FF4500,#FF6A33);
    border-radius:12px; display:flex; align-items:center; justify-content:center;
    box-shadow:0 4px 14px rgba(255,69,0,.3); flex-shrink:0; font-size:20px;
}
.app-title {
    font-size:20px; font-weight:800; letter-spacing:-.4px;
    background:linear-gradient(135deg,#fff,#aaa);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}
.app-badge {
    font-size:11px; font-weight:700; padding:3px 10px; border-radius:20px;
    background:rgba(34,197,94,.1); color:#4ade80 !important;
    border:1px solid rgba(34,197,94,.25);
}
.app-sub { color:#7a7a86 !important; font-size:12.5px; margin-left:auto; }

/* Content policy notice */
.content-policy {
    background:rgba(255,69,0,.06); border:1px solid rgba(255,69,0,.22);
    border-radius:12px; padding:10px 16px; margin-bottom:10px;
    color:#b6b6c0 !important; font-size:12px; line-height:1.5;
}
.content-policy a { color:#FF7A4D !important; font-weight:600; text-decoration:none; }
.content-policy a:hover { text-decoration:underline; }

/* Section headings */
.section-label h3, .section-label p {
    font-size:11px !important; font-weight:700 !important; color:#777 !important;
    text-transform:uppercase !important; letter-spacing:1px !important;
    margin:6px 0 2px 0 !important;
}

/* Quick-prompt chips */
.quick-prompts { gap:8px !important; }
.quick-prompts button {
    background:rgba(255,69,0,.1) !important; border:1px solid rgba(255,69,0,.25) !important;
    color:#FF7A4D !important; border-radius:20px !important; font-size:12px !important;
    font-weight:600 !important; min-width:0 !important;
}
.quick-prompts button:hover {
    background:rgba(255,69,0,.2) !important; border-color:#FF4500 !important; color:#fff !important;
}

/* Run button */
.run-btn button {
    font-size:15px !important; font-weight:800 !important;
    box-shadow:0 4px 20px rgba(255,69,0,.28) !important;
}

/* Prompt box: allow it to grow, but cap the height so a very long quick-prompt
   scrolls inside the box instead of pushing the whole page down. The JS resize
   (wired to the chips) sets an explicit height within this cap. */
#prompt-box textarea {
    max-height:45vh !important;
    overflow-y:auto !important;
    line-height:1.5 !important;
}

/* ─── Mobile / Android responsive ───────────────────────────────────────────
   Phones (and most Android browsers) sit below ~768px. Below that we go full
   width, stack the two-up input/result columns, stack the prompt + Edit button,
   wrap the 4-slider settings row, and enlarge tap targets. Everything is guarded
   so the desktop layout above is untouched on wider screens. */
* { box-sizing:border-box; }
img, .gradio-container img { max-width:100% !important; height:auto; }

@media (max-width: 768px) {
    /* Kill side scroll and reclaim horizontal space */
    html, body { overflow-x:hidden !important; }
    .gradio-container {
        max-width:100% !important; margin:6px auto !important; padding:0 8px !important;
    }
    #col-container { max-width:100% !important; padding:0 !important; }

    /* Stack the input column and the result column vertically, each full width */
    .main-row { flex-wrap:wrap !important; gap:10px !important; }
    .main-row > .io-col {
        min-width:100% !important; flex:1 1 100% !important;
    }

    /* Header: let it wrap, shrink the title, drop the subtitle onto its own line */
    .app-header { flex-wrap:wrap; padding:12px 14px !important; gap:10px; }
    .app-title { font-size:17px; }
    .app-sub { margin-left:0 !important; width:100%; }

    /* Prompt box + Edit button stack, both full width and comfortably tappable */
    .prompt-row { flex-wrap:wrap !important; gap:8px !important; }
    .prompt-row > * { min-width:100% !important; flex:1 1 100% !important; }
    .run-btn button { width:100% !important; min-height:48px !important; }

    /* Advanced settings: 4 sliders side-by-side is unusable on a phone → 2 per row */
    .settings-row { flex-wrap:wrap !important; gap:12px !important; }
    .settings-row > * { min-width:calc(50% - 6px) !important; flex:1 1 calc(50% - 6px) !important; }

    /* Bigger, finger-friendly quick-prompt chips that wrap freely */
    .quick-prompts { gap:8px !important; }
    .quick-prompts button {
        font-size:13px !important; padding:9px 14px !important;
        min-height:44px !important; flex:0 0 auto !important;
    }

    /* Keep galleries from eating the whole screen */
    .grid-wrap, .gradio-gallery, .gallery { max-height:58vh !important; }
}

/* Very small phones (older/compact Androids) — one slider per row */
@media (max-width: 420px) {
    .settings-row > * { min-width:100% !important; flex:1 1 100% !important; }
    .app-sub { display:none; }
}
"""

with gr.Blocks(title="Qwen-Image-Edit") as demo:
    with gr.Column(elem_id="col-container"):
        gr.HTML("""
        <div class="app-header">
          <div class="app-logo">🚀</div>
          <span class="app-title">Qwen-Image-Edit</span>
          <span class="app-badge">4-Step Fast</span>
          <span class="app-sub">AIO · prompt-driven image editing</span>
        </div>
        <div class="content-policy">
          By using this tool, you agree to comply with the
          <a href="https://huggingface.co/content-guidelines" target="_blank" rel="noopener noreferrer">Hugging Face Content Policy</a>.
          You are solely responsible for any images generated. The author assumes no liability for user-generated outputs.
        </div>
        """)
        with gr.Row(elem_classes="main-row"):
            with gr.Column(elem_classes="io-col"):
                upload_files = gr.File(
                    label="Upload image(s) — select several at once, drag-n-drop, or paste (Ctrl+V)",
                    file_count="multiple",
                    file_types=["image"],
                    type="filepath",
                    elem_id="upload-files",
                )
                # Clipboard paste target. gr.Image natively supports Ctrl+V paste and a
                # "paste from clipboard" button. A page-wide paste listener (added at the
                # bottom) also routes Ctrl+V from anywhere on the page into this box, so
                # pasting behaves just like drag-n-drop. Pasted images are appended to the
                # Input Images gallery and this box clears itself for the next paste.
                paste_image = gr.Image(
                    label="📋 Paste image here (Ctrl+V) — or click the clipboard icon",
                    type="pil",
                    sources=["clipboard", "upload"],
                    height=150,
                    elem_id="paste-image",
                )
                input_images = gr.Gallery(
                    label="Input Images",
                    show_label=True,
                    type="pil",
                    interactive=True,
                    columns=4,
                    height=260,
                )
                clear_inputs_btn = gr.Button("🗑️ Clear input images", size="sm")

            with gr.Column(elem_classes="io-col"):
                result = gr.Gallery(label="Result", show_label=False, type="pil", interactive=False)
                # Add this button right after the result gallery - initially hidden
                use_output_btn = gr.Button("↗️ Use as input", variant="secondary", size="sm", visible=False)

        with gr.Row(elem_classes="prompt-row"):
            prompt = gr.Text(
                    label="Prompt",
                    show_label=False,
                    placeholder="describe the edit instruction",
                    container=False,
                    elem_id="prompt-box",
                    lines=1,
                    max_lines=20,
            )
            run_button = gr.Button("🚀 Edit!", variant="primary", elem_classes="run-btn")

        gr.Markdown("### ⚡ Quick Prompts", elem_classes="section-label")
        _chips = []  # wired to the prompt box in the events section below.
        with gr.Row(elem_classes="quick-prompts"):
            for _label, _ptext in QUICK_PROMPTS:
                _chip = gr.Button(_label, size="sm", scale=0)
                _chips.append((_chip, _ptext))

        with gr.Accordion("Advanced Settings", open=False):
            negative_prompt = gr.Text(
                label="Negative prompt",
                placeholder="describe what to avoid (leave empty for none)",
                value="",
            )

            seed = gr.Slider(
                label="Seed",
                minimum=0,
                maximum=MAX_SEED,
                step=1,
                value=0,
            )

            randomize_seed = gr.Checkbox(label="Randomize seed", value=True)

            with gr.Row(elem_classes="settings-row"):

                true_guidance_scale = gr.Slider(
                    label="True guidance scale",
                    minimum=1.0,
                    maximum=10.0,
                    step=0.1,
                    value=1.0
                )

                num_inference_steps = gr.Slider(
                    label="Number of inference steps",
                    minimum=1,
                    maximum=40,
                    step=1,
                    value=4,
                )
                
                height = gr.Slider(
                    label="Height",
                    minimum=256,
                    maximum=2048,
                    step=8,
                    value=None,
                )
                
                width = gr.Slider(
                    label="Width",
                    minimum=256,
                    maximum=2048,
                    step=8,
                    value=None,
                )
                
                
                rewrite_prompt = gr.Checkbox(label="Rewrite prompt", value=True)

            zerogpu_budget = gr.Slider(
                label="ZeroGPU max duration (0 = auto)",
                minimum=0,
                maximum=120,
                step=5,
                value=0,
            )

        # gr.Examples(examples=examples, inputs=[prompt], outputs=[result, seed], fn=infer, cache_examples=False)

        # --- History (this session) + persistent Telegram archive ---
        history_state = gr.State([])
        with gr.Accordion("📜 History (this session)", open=False, visible=False):
            history_gallery = gr.Gallery(
                label="Input → Output (newest first)",
                columns=2, height=420, show_label=True,
            )
            history_table = gr.Dataframe(
                headers=["Time", "Prompt", "Seed", "Steps", "CFG", "Size", "Rewrite"],
                datatype=["str", "str", "number", "number", "number", "str", "bool"],
                wrap=True, interactive=False,
            )
            clear_hist_btn = gr.Button("🗑️ Clear session history", size="sm")

    # Holds the wall-clock time the request was received, so infer() can log GPU wait time.
    start_state = gr.State(None)
    # Holds the REAL ZeroGPU accounting (reserved/used seconds) produced by infer(), so
    # the archive can record actual usage instead of the (often 0) budget slider value.
    gpu_stats_state = gr.State({})

    # Step 0 (CPU): stamp the request-received time BEFORE the GPU is requested.
    start_event = gr.on(
        triggers=[run_button.click, prompt.submit],
        fn=mark_start,
        inputs=None,
        outputs=[start_state],
    )

    run_event = start_event.then(
        fn=infer,
        inputs=[
            start_state,
            input_images,
            prompt,
            negative_prompt,
            seed,
            randomize_seed,
            true_guidance_scale,
            num_inference_steps,
            height,
            width,
            rewrite_prompt,
            zerogpu_budget,
        ],
        # Image goes straight into the visible Result gallery so the queue wait, GPU
        # progress bar, and step counter all show up in the output box during generation.
        outputs=[result, seed, use_output_btn, gpu_stats_state],
    )

    # CPU step (no GPU cost): the image is already shown; kick off the Telegram archive
    # in a background thread. Running here — not inside infer — keeps the network upload
    # off the ZeroGPU clock so it can't abort the GPU task.
    reveal_event = run_event.then(
        fn=send_archive_background,
        inputs=[
            result,
            input_images,
            prompt,
            negative_prompt,
            seed,
            randomize_seed,
            true_guidance_scale,
            num_inference_steps,
            height,
            width,
            rewrite_prompt,
            zerogpu_budget,
            gpu_stats_state,
        ],
        outputs=None,
        # Keep the archive step completely off the public API: api_name=False means no
        # named route and no entry in the API docs, so nobody using the app via API can
        # see or call it. It still runs as a chained UI event in the browser.
        api_name=False,
    )

    # Update the in-session history (Telegram archive is already sending in the background).
    reveal_event.then(
        fn=archive_and_update_history,
        inputs=[
            input_images,
            prompt,
            seed,
            randomize_seed,
            true_guidance_scale,
            num_inference_steps,
            height,
            width,
            rewrite_prompt,
            zerogpu_budget,
            result,
            history_state,
        ],
        outputs=[history_state, history_gallery, history_table],
        # Also hidden from the API for the same reason (its name references the archive).
        api_name=False,
    )

    clear_hist_btn.click(
        fn=clear_history,
        inputs=None,
        outputs=[history_state, history_gallery, history_table],
    )

    # Append uploaded files into the input gallery (keeps existing images).
    upload_files.upload(
        fn=add_uploaded_images,
        inputs=[upload_files, input_images],
        outputs=[input_images, upload_files],
    )

    # Append a clipboard-pasted (Ctrl+V) image into the input gallery, then clear the box.
    paste_image.change(
        fn=add_pasted_image,
        inputs=[paste_image, input_images],
        outputs=[input_images, paste_image],
    )

    # Page-wide Ctrl+V: capture a pasted image from ANYWHERE on the page and feed it into
    # the paste box's file input (falling back to the uploader), so paste works just like
    # drag-n-drop without the user having to click into the paste box first. Wired once.
    _global_paste_js = """
    () => {
        if (window.__qwenPasteWired) return;
        window.__qwenPasteWired = true;
        window.addEventListener('paste', (e) => {
            const cd = e.clipboardData || window.clipboardData;
            if (!cd) return;
            const items = cd.items || [];
            let file = null;
            for (const it of items) {
                if (it.kind === 'file' && it.type && it.type.indexOf('image/') === 0) {
                    file = it.getAsFile();
                    if (file) break;
                }
            }
            if (!file) return;  // no image on the clipboard (e.g. plain text) — ignore
            const input =
                document.querySelector('#paste-image input[type=file]') ||
                document.querySelector('#upload-files input[type=file]');
            if (!input) return;
            const dt = new DataTransfer();
            dt.items.add(file);
            input.files = dt.files;
            input.dispatchEvent(new Event('change', { bubbles: true }));
            e.preventDefault();
        }, true);
    }
    """
    demo.load(fn=None, inputs=None, outputs=None, js=_global_paste_js)

    clear_inputs_btn.click(fn=lambda: [], inputs=None, outputs=[input_images])

    # Quick-prompt chips fill the prompt box.
    # Gradio's textarea only auto-grows on real user input events; setting the value
    # programmatically (as a chip does) doesn't fire one, so the box stays 1 line tall
    # and scrolls. After the chip sets the value, run a tiny JS step that resizes the
    # textarea to fit its content (capped so a long prompt scrolls instead of filling
    # the screen). Works on desktop and Android Chrome alike.
    _resize_prompt_js = """
    () => {
        const el = document.querySelector('#prompt-box textarea');
        if (el) {
            el.style.height = 'auto';
            el.style.height = Math.min(el.scrollHeight + 2, window.innerHeight * 0.45) + 'px';
        }
    }
    """
    for _chip, _ptext in _chips:
        _chip.click(fn=lambda p=_ptext: p, inputs=None, outputs=prompt).then(
            fn=None, inputs=None, outputs=None, js=_resize_prompt_js
        )

    # Add the new event handler for the "Use Output as Input" button
    use_output_btn.click(
        fn=use_output_as_input,
        inputs=[result],
        outputs=[input_images]
    )

if __name__ == "__main__":
    # Launch Gradio the way the Space expects (it manages the host/port), but don't
    # block yet, so we can register a plain /health route on the FastAPI app Gradio
    # serves. theme/css are passed here per Gradio 6.0 (moved off the Blocks ctor).
    #
    # ssr_mode=False is REQUIRED for /health to work on Hugging Face Spaces. In Spaces,
    # Gradio 6 defaults SSR ON, which runs a SvelteKit *Node* server in front of Python.
    # That Node server intercepts every non-API path (/, /health, /openapi.json, ...) and
    # renders the SPA itself (responses carry `x-sveltekit-page: true`), so a route added
    # to the Python FastAPI app below is never reached and /health returns the HTML page.
    # Disabling SSR makes Python's FastAPI own all routing, so /health returns our JSON.
    app, local_url, share_url = demo.launch(
        theme=theme,
        css=css,
        mcp_server=True,
        ssr_mode=False,
        prevent_thread_lock=True,
    )

    # India Standard Time (UTC+05:30) — fixed offset so the log is correct regardless
    # of the Space container's system timezone (Spaces run in UTC).
    IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))

    @app.get("/health")
    def health(request: Request):
        """Lightweight liveness/readiness probe (returns 200 when the app is up)."""
        now_ist = datetime.datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
        client = request.client.host if request.client else "?"
        print(f"[health] {now_ist} IST — check from {client}", flush=True)
        return {"status": "ok", "time_ist": now_ist}

    # Defensive: Gradio serves the SvelteKit frontend for unknown paths, and Starlette
    # matches routes in registration order (first match wins). On Gradio 6.1 a /health
    # route appended after launch() already resolves correctly, but moving the just-added
    # route to the front of the table guarantees it is matched before any current or
    # future frontend fallback, so /health always returns JSON.
    app.router.routes.insert(0, app.router.routes.pop())

    # Block the main thread so the server keeps running (launch returned early above).
    demo.block_thread()
