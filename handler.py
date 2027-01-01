import base64
import io
import os
import subprocess
import tempfile
import urllib.request
import wave

import imageio.v3 as iio
import numpy as np
import runpod
import torch
from diffusers import LTX2ConditionPipeline, LTX2Pipeline
from diffusers.pipelines.ltx2 import utils as ltx2_utils
from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
from PIL import Image

DEFAULT_NEG = (
    "subtitles, captions, on-screen text, letters, typography, watermark, logo, "
    "red badge, corner icon, UI overlay, speech bubble, blurry, distorted face, "
    "extra limbs, deformed hands, jitter, flicker, low quality, artifacts"
)
DISTILLED_SIGMAS = getattr(ltx2_utils, "DISTILLED_SIGMA_VALUES", None)

if os.path.isdir("/runpod-volume"):
    os.environ.setdefault("HF_HOME", "/runpod-volume/hf_cache")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/runpod-volume/hf_cache/hub")

MODEL_ID = os.environ.get("LTX_MODEL_ID", "diffusers/LTX-2.3-Distilled-Diffusers")
FPS = int(os.environ.get("LTX_FPS", "24"))
STEPS = int(os.environ.get("LTX_STEPS", "8"))

_t2v_pipe = None
_i2v_pipe = None


def get_t2v_pipe():
    global _t2v_pipe
    if _t2v_pipe is None:
        _t2v_pipe = LTX2Pipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
        _t2v_pipe.enable_model_cpu_offload()
        if hasattr(_t2v_pipe, "vae") and hasattr(_t2v_pipe.vae, "enable_tiling"):
            _t2v_pipe.vae.enable_tiling()
    return _t2v_pipe


def get_i2v_pipe():
    global _i2v_pipe
    if _i2v_pipe is None:
        _i2v_pipe = LTX2ConditionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
        _i2v_pipe.enable_model_cpu_offload()
        if hasattr(_i2v_pipe, "vae") and hasattr(_i2v_pipe.vae, "enable_tiling"):
            _i2v_pipe.vae.enable_tiling()
    return _i2v_pipe


def snap_dim_32(val: int, default: int) -> int:
    v = int(val or default)
    return max(256, (v // 32) * 32)


def snap_frames_8n1(duration_sec: float, fps: int = FPS) -> int:
    raw = max(4.0, min(8.5, float(duration_sec or 5.0))) * fps
    k = max(6, min(24, round((raw - 1) / 8)))
    return k * 8 + 1


def load_conditioning_image(scene: dict, width: int, height: int):
    b64 = (scene.get("image_base64") or "").strip()
    if b64:
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        return img.resize((width, height), Image.Resampling.LANCZOS)

    url = (scene.get("image_url") or scene.get("image") or "").strip()
    if url:
        req = urllib.request.Request(url, headers={"User-Agent": "AgentHowl-Worker/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            img = Image.open(io.BytesIO(resp.read())).convert("RGB")
            return img.resize((width, height), Image.Resampling.LANCZOS)
    return None


def build_av_prompt(scene: dict, language: str) -> str:
    visual = (scene.get("prompt") or "").strip()
    # Prefer Roman/Hinglish cue if supplied so LTX-2.3 doesn't draw garbled Devanagari text!
    spoken = (scene.get("spoken_roman") or "").strip()
    character = (scene.get("character") or "character").strip()
    if spoken:
        return (
            f"{visual} "
            f"Clear expressive 2D feature-film animation acting, natural lip-sync and facial expressions. "
            f"Audio only (do NOT draw any text or subtitles on screen): {character} speaks expressively in {language} saying {spoken} with crisp funny tone and subtle village courtyard ambience. "
            f"Clean raw animation frame, completely free of text, captions, logos, or badges."
        )
    return (
        f"{visual} "
        f"Clean raw animation frame, completely free of text, captions, subtitles, logos, or badges."
    )


def save_av_mp4(video_np, audio_tensor, audio_sr: int, fps: int, out_mp4: str):
    with tempfile.TemporaryDirectory() as tdir:
        silent_mp4 = os.path.join(tdir, "video.mp4")
        frames = np.asarray(video_np)
        if frames.dtype != np.uint8:
            if frames.max() <= 1.5:
                frames = np.clip(frames * 255.0, 0, 255).astype(np.uint8)
            else:
                frames = np.clip(frames, 0, 255).astype(np.uint8)
        iio.imwrite(silent_mp4, frames, fps=fps, codec="libx264", pixelformat="yuv420p")

        if audio_tensor is not None:
            aud = audio_tensor.detach().float().cpu().numpy()
            if aud.ndim == 1:
                aud = aud[:, None]
            elif aud.ndim == 2 and aud.shape[0] <= 2 and aud.shape[1] > 2:
                aud = aud.T
            pcm = np.clip(aud * 32767.0, -32768, 32767).astype(np.int16)
            wav_path = os.path.join(tdir, "audio.wav")
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(pcm.shape[1])
                wf.setsampwidth(2)
                wf.setframerate(int(audio_sr))
                wf.writeframes(pcm.tobytes())

            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", silent_mp4,
                    "-i", wav_path,
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
                    "-shortest",
                    "-movflags", "+faststart",
                    out_mp4,
                ],
                check=True,
            )
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", silent_mp4,
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    out_mp4,
                ],
                check=True,
            )


def render_ltx2_clip(scene: dict, language: str, out_mp4: str, width: int, height: int):
    num_frames = snap_frames_8n1(scene.get("durationSec", 5.0), FPS)
    prompt = build_av_prompt(scene, language)
    neg = (scene.get("negative_prompt") or DEFAULT_NEG).strip()
    seed = int(scene.get("seed", -1))
    generator = torch.Generator(device="cuda").manual_seed(seed) if seed >= 0 else None
    cond_img = load_conditioning_image(scene, width, height)
    steps = int(scene.get("steps") or STEPS)

    common = dict(
        prompt=prompt,
        negative_prompt=neg,
        width=width,
        height=height,
        num_frames=num_frames,
        frame_rate=float(FPS),
        num_inference_steps=steps,
        guidance_scale=1.0,
        generator=generator,
        output_type="np",
        return_dict=False,
    )
    if DISTILLED_SIGMAS is not None and steps == 8:
        common["sigmas"] = DISTILLED_SIGMAS

    if cond_img is not None:
        pipe = get_i2v_pipe()
        conditions = [LTX2VideoCondition(frames=cond_img, index=0, strength=1.0)]
        result = pipe(conditions=conditions, **common)
    else:
        pipe = get_t2v_pipe()
        result = pipe(**common)

    video = result[0]
    audio = result[1] if len(result) > 1 else None
    voc_cfg = getattr(getattr(pipe, "vocoder", None), "config", None)
    audio_sr = getattr(voc_cfg, "output_sampling_rate", 24000)

    save_av_mp4(
        video[0],
        audio[0] if audio is not None else None,
        audio_sr,
        FPS,
        out_mp4,
    )


def normalize_and_stitch(clip_paths, out_mp4: str):
    if len(clip_paths) == 1:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", clip_paths[0],
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart",
                out_mp4,
            ],
            check=True,
        )
        return

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        for p in clip_paths:
            tf.write(f"file '{p}'\n")
        concat_txt = tf.name
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "concat", "-safe", "0", "-i", concat_txt,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart",
                out_mp4,
            ],
            check=True,
        )
    finally:
        if os.path.exists(concat_txt):
            os.remove(concat_txt)


def handler(event):
    inp = event.get("input", {})
    scenes = inp.get("scenes", [])
    language = inp.get("language", "Hindi")
    width = snap_dim_32(inp.get("width", 704), 704)
    height = snap_dim_32(inp.get("height", 1280), 1280)

    if not scenes:
        return {"error": "No scenes provided."}

    with tempfile.TemporaryDirectory() as tmp:
        clip_paths = []
        for idx, sc in enumerate(scenes[:2]):
            clip_mp4 = os.path.join(tmp, f"scene_{idx}.mp4")
            render_ltx2_clip(sc, language, clip_mp4, width, height)
            clip_paths.append(clip_mp4)

        final_mp4 = os.path.join(tmp, "final_comedy_ltx23_i2v.mp4")
        normalize_and_stitch(clip_paths, final_mp4)

        with open(final_mp4, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")

        return {
            "status": "done",
            "model": MODEL_ID,
            "mode": "i2v" if (scenes[0].get("image_base64") or scenes[0].get("image_url")) else "t2v",
            "native_audio": True,
            "video_base64": b64,
            "width": width,
            "height": height,
            "scene_count": len(clip_paths),
        }


runpod.serverless.start({"handler": handler})
