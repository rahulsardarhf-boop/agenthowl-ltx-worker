# AgentHowl — Cheapest LTX Serverless Docker Worker (`480×832` Vertical 9:16)

Lowest-cost RunPod Serverless worker using **Lightricks LTX-Video** (`~10 GB VRAM`, fits cheap 24 GB GPUs like `L4`, `RTX A5000`, `RTX 3090`, `RTX 4090`) + **free `edge-tts`** Hindi/Bengali/English voices + **`ffmpeg`** stitch (no meme outro).

## Build Without a PC (Free GitHub Actions)
Push this repo to GitHub — the included workflow `.github/workflows/build-ltx-worker.yml` automatically builds and pushes your Docker image to:
```
ghcr.io/<YOUR_GITHUB_USERNAME>/agenthowl-ltx-worker:latest
```

## Deploy on RunPod Serverless (Phone-Friendly)
1. **Optional (Recommended for fast cold starts):** Create a **Network Volume** (`30 GB` ≈ `$2.70/mo`) and mount it at `/runpod-volume` so weights download only once.
2. **Serverless → + New Endpoint → Custom Docker Image:**
   - **Container Image:** `ghcr.io/<YOUR_GITHUB_USERNAME>/agenthowl-ltx-worker:latest`
   - **GPU:** `RTX 4090` / `L4` / `RTX A5000` (`24 GB`)
   - **Active / Min Workers:** `0` *(₹0 idle bill!)*
   - **Max Workers:** `1`
   - **Container Disk:** `30 GB`
   - **Optional Env Vars:**
     - `LTX_MODEL_ID=Lightricks/LTX-Video` *(default — cheapest!)*
     - `LTX_STEPS=20` *(raise to 28 for sharper frames, lower to 14 for cheapest speed)*
3. Copy your endpoint URL:
   ```
   https://api.runpod.ai/v2/<YOUR_ENDPOINT_ID>/runsync
   ```
4. Set on **AgentHowl**:
   - `RUNPOD_ENDPOINT_URL=https://api.runpod.ai/v2/<YOUR_ENDPOINT_ID>/runsync`
   - `RUNPOD_API_KEY=<YOUR_RUNPOD_API_KEY>`
