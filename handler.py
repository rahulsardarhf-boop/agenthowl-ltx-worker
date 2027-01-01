import asyncio
import base64
import os
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import edge_tts
import runpod
import torch
from diffusers import LTXImageToVideoPipeline, LTXPipeline
from diffusers.utils import export_to_video, load_image

# Store Hugging Face weights on RunPod Network Volume when mounted
if os.path.isdir("/runpod-volume"):
    os.environ.setdefault("HF_HOME", "/runpod-volume/hf_cache")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/runpod-volume/hf_cache/hub")

MODEL_ID = os.environ.get("LTX_MODEL_ID", "Lightricks/LTX-Video")
FPS = int(os.environ.get("LTX_FPS", "24"))
STEPS = int(os.environ.get("LTX_STEPS", "20"))
GUIDANCE = float(os.environ.get("LTX_GUIDANCE", "3.0"))
NEG_PROMPT = (
    "blurry, distorted face, extra limbs, low quality, jitter, "
    "text overlay, subtitle, watermark, logo"
)

FALLBACK_VOICE = {
    "hi-IN-MadhurNeural": "hi-IN-SwaraNeural",
    "bn-IN-BashkarNeural": "bn-IN-TanishaaNeural",
    "en-IN-PrabhatNeural": "en-US-AriaNeural",
}

_t2v_pipe = None
_i2v_pipe = None


def get_t2v_pipe():
    global _t2v_pipe
    if _t2v_pipe is None:
        _t2v_pipe = LTXPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
        _t2v_pipe.enable_model_cpu_offload()
        _t2v_pipe.vae.enable_tiling()
    return _t2v_pipe


def get_i2v_pipe():
    global _i2v_pipe
    if _i2v_pipe is None:
        _i2v_pipe = LTXImageToVideoPipeline.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16
        )
        _i2v_pipe.enable_model_cpu_offload()
        _i2v_pipe.vae.enable_tiling()
    return _i2v_pipe


def snap_dim_32(val: int, default: int) -> int:
    v = int(val or default)
    return max(256, (v // 32) * 32)


def snap_frames_8n1(duration_sec: float, fps: int = FPS) -> int:
    # LTX Video-VAE requires num_frames = 8 * k + 1
    raw = max(4.0, min(8.5, float(duration_sec or 6.0))) * fps
    k = max(6, min(24, round((raw - 1) / 8)))
    return k * 8 + 1


def probe_duration(path: str) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            path,
        ],
        text=True,
    ).strip()
    return float(out)


async def synth_voice_with_retry(text: str, voice: str, out_mp3: str):
    attempts = [
        (voice, "+5%"),
        (voice, "+0%"),
        (FALLBACK_VOICE.get(voice, voice), "+0%"),
    ]
    last_err = None
    for idx, (v, rate) in enumerate(attempts):
        try:
            comm = edge_tts.Communicate(text=text, voice=v, rate=rate)
            await comm.save(out_mp3)
            if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 500:
                return
        except Exception as e:
            last_err = e
            await asyncio.sleep(1.0 + idx * 1.0)
    raise last_err


def download_image(url: str, dst: str):
    req = urllib.request.Request(url, headers={"User-Agent": "AgentHowl-Worker/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        Path(dst).write_bytes(resp.read())


def render_ltx_clip(scene: dict, num_frames: int, out_silent_mp4: str, width: int, height: int):
    prompt = scene.get("prompt", "funny 2D cartoon comedy scene, expressive acting")
    image_url = (scene.get("image_url") or scene.get("image") or "").strip()
    seed = int(scene.get("seed", -1))
    generator = torch.Generator(device="cuda").manual_seed(seed) if seed >= 0 else None

    if image_url:
        pipe = get_i2v_pipe()
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            img_path = tf.name
        try:
            download_image(image_url, img_path)
            img = load_image(img_path).resize((width, height))
            frames = pipe(
                image=img,
                prompt=prompt,
                negative_prompt=NEG_PROMPT,
                width=width,
                height=height,
                num_frames=num_frames,
                num_inference_steps=STEPS,
                guidance_scale=GUIDANCE,
                generator=generator,
            ).frames[0]
        finally:
            if os.path.exists(img_path):
                os.remove(img_path)
    else:
        pipe = get_t2v_pipe()
        frames = pipe(
            prompt=prompt,
            negative_prompt=NEG_PROMPT,
            width=width,
            height=height,
            num_frames=num_frames,
            num_inference_steps=STEPS,
            guidance_scale=GUIDANCE,
            generator=generator,
        ).frames[0]

    export_to_video(frames, out_silent_mp4, fps=FPS)


def mux_audio(silent_mp4: str, audio_mp3: str, out_mp4: str):
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", silent_mp4,
            "-i", audio_mp3,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
            "-shortest",
            "-movflags", "+faststart",
            out_mp4,
        ],
        check=True,
    )


def run_async_safe(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def handler(event):
    inp = event.get("input", {})
    scenes = inp.get("scenes", [])
    width = snap_dim_32(inp.get("width", 480), 480)
    height = snap_dim_32(inp.get("height", 832), 832)

    if not scenes:
        return {"error": "No scenes provided."}

    with tempfile.TemporaryDirectory() as tmp:
        clip_paths = []
        for idx, sc in enumerate(scenes[:2]):
            audio_mp3 = os.path.join(tmp, f"scene_{idx}.mp3")
            silent_mp4 = os.path.join(tmp, f"scene_{idx}_silent.mp4")
            muxed_mp4 = os.path.join(tmp, f"scene_{idx}.mp4")

            voice = sc.get("voice", "hi-IN-MadhurNeural")
            dialogue = (sc.get("dialogue") or "").strip()
            if dialogue:
                run_async_safe(synth_voice_with_retry(dialogue, voice, audio_mp3))
                aud_dur = probe_duration(audio_mp3)
                target_dur = max(float(sc.get("durationSec", 6.0)), aud_dur + 0.4)
            else:
                target_dur = float(sc.get("durationSec", 6.0))

            num_frames = snap_frames_8n1(target_dur, FPS)
            render_ltx_clip(sc, num_frames, silent_mp4, width, height)

            if dialogue and os.path.exists(audio_mp3):
                mux_audio(silent_mp4, audio_mp3, muxed_mp4)
                clip_paths.append(muxed_mp4)
            else:
                clip_paths.append(silent_mp4)

        concat_txt = os.path.join(tmp, "concat.txt")
        with open(concat_txt, "w", encoding="utf-8") as f:
            for p in clip_paths:
                f.write(f"file '{p}'\n")

        final_mp4 = os.path.join(tmp, "final_comedy.mp4")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "concat", "-safe", "0", "-i", concat_txt,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k",
                "-movflags", "+faststart",
                final_mp4,
            ],
            check=True,
        )

        with open(final_mp4, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")

        return {
            "status": "done",
            "model": MODEL_ID,
            "video_base64": b64,
            "width": width,
            "height": height,
            "scene_count": len(clip_paths),
        }


runpod.serverless.start({"handler": handler})
