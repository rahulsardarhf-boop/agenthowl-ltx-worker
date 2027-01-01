import base64
import os
import subprocess
import tempfile
import wave

import imageio.v3 as iio
import numpy as np
import runpod
import torch
from diffusers import LTX2Pipeline
from diffusers.pipelines.ltx2 import utils as ltx2_utils

DEFAULT_NEG = getattr(
    ltx2_utils,
    "DEFAULT_NEGATIVE_PROMPT",
    "blurry, distorted face, extra limbs, low quality, jitter, text overlay, subtitle, watermark, logo",
)
DISTILLED_SIGMAS = getattr(ltx2_utils, "DISTILLED_SIGMA_VALUES", None)

# Store Hugging Face weights on RunPod Network Volume when mounted
if os.path.isdir("/runpod-volume"):
    os.environ.setdefault("HF_HOME", "/runpod-volume/hf_cache")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/runpod-volume/hf_cache/hub")

MODEL_ID = os.environ.get("LTX_MODEL_ID", "diffusers/LTX-2.3-Distilled-Diffusers")
FPS = int(os.environ.get("LTX_FPS", "24"))
STEPS = int(os.environ.get("LTX_STEPS", "8"))

_pipe = None


def get_pipe():
    global _pipe
    if _pipe is None:
        _pipe = LTX2Pipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
        _pipe.enable_model_cpu_offload()
        if hasattr(_pipe, "vae") and hasattr(_pipe.vae, "enable_tiling"):
            _pipe.vae.enable_tiling()
    return _pipe


def snap_dim_32(val: int, default: int) -> int:
    v = int(val or default)
    return max(256, (v // 32) * 32)


def snap_frames_8n1(duration_sec: float, fps: int = FPS) -> int:
    raw = max(4.0, min(8.5, float(duration_sec or 6.0))) * fps
    k = max(6, min(24, round((raw - 1) / 8)))
    return k * 8 + 1


def build_av_prompt(scene: dict, language: str) -> str:
    visual = (scene.get("prompt") or "").strip()
    dialogue = (scene.get("dialogue") or "").strip()
    character = (scene.get("character") or "character").strip()
    if dialogue:
        return (
            f"{visual} "
            f"The {character} speaks naturally and expressively in {language} with lip-synced mouth movements and comic timing, saying: \"{dialogue}\". "
            f"Clear expressive voice, lively facial acting, crisp natural room ambience and subtle comedy sound cues, no subtitles, no text, no watermark."
        )
    return visual


def save_av_mp4(video_np, audio_tensor, audio_sr: int, fps: int, out_mp4: str):
    """Write numpy video frames + float audio tensor cleanly to H.264/AAC MP4 via ffmpeg."""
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
            # Normalize shape to (samples, channels)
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
                    "-c:v", "copy",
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
                    "-c:v", "copy",
                    "-movflags", "+faststart",
                    out_mp4,
                ],
                check=True,
            )


def render_ltx2_clip(scene: dict, language: str, out_mp4: str, width: int, height: int):
    pipe = get_pipe()
    num_frames = snap_frames_8n1(scene.get("durationSec", 6.0), FPS)
    prompt = build_av_prompt(scene, language)
    seed = int(scene.get("seed", -1))
    generator = torch.Generator(device="cuda").manual_seed(seed) if seed >= 0 else None

    kwargs = dict(
        prompt=prompt,
        negative_prompt=DEFAULT_NEG,
        width=width,
        height=height,
        num_frames=num_frames,
        frame_rate=float(FPS),
        num_inference_steps=STEPS,
        guidance_scale=1.0,
        generator=generator,
        output_type="np",
        return_dict=False,
    )
    if DISTILLED_SIGMAS is not None:
        kwargs["sigmas"] = DISTILLED_SIGMAS

    result = pipe(**kwargs)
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
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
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
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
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
    width = snap_dim_32(inp.get("width", 512), 512)
    height = snap_dim_32(inp.get("height", 832), 832)

    if not scenes:
        return {"error": "No scenes provided."}

    with tempfile.TemporaryDirectory() as tmp:
        clip_paths = []
        for idx, sc in enumerate(scenes[:2]):
            clip_mp4 = os.path.join(tmp, f"scene_{idx}.mp4")
            render_ltx2_clip(sc, language, clip_mp4, width, height)
            clip_paths.append(clip_mp4)

        final_mp4 = os.path.join(tmp, "final_comedy_ltx23.mp4")
        normalize_and_stitch(clip_paths, final_mp4)

        with open(final_mp4, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")

        return {
            "status": "done",
            "model": MODEL_ID,
            "native_audio": True,
            "video_base64": b64,
            "width": width,
            "height": height,
            "scene_count": len(clip_paths),
        }


runpod.serverless.start({"handler": handler})
