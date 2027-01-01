import base64
import os
import subprocess
import tempfile

import runpod
import torch
from diffusers import LTX2Pipeline
from diffusers.pipelines.ltx2.export_utils import encode_video
from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT, DISTILLED_SIGMA_VALUES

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


def render_ltx2_clip(scene: dict, language: str, out_mp4: str, width: int, height: int):
    pipe = get_pipe()
    num_frames = snap_frames_8n1(scene.get("durationSec", 6.0), FPS)
    prompt = build_av_prompt(scene, language)
    seed = int(scene.get("seed", -1))
    generator = torch.Generator(device="cuda").manual_seed(seed) if seed >= 0 else None

    result = pipe(
        prompt=prompt,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        width=width,
        height=height,
        num_frames=num_frames,
        frame_rate=float(FPS),
        num_inference_steps=STEPS,
        sigmas=DISTILLED_SIGMA_VALUES,
        guidance_scale=1.0,
        generator=generator,
        output_type="np",
        return_dict=False,
    )

    video, audio = result[0], result[1]
    sample_rate = getattr(getattr(pipe, "vocoder", None), "config", None)
    audio_sr = getattr(sample_rate, "output_sampling_rate", 24000)

    encode_video(
        video[0],
        fps=FPS,
        audio=audio[0].float().cpu(),
        audio_sample_rate=audio_sr,
        output_path=out_mp4,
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
