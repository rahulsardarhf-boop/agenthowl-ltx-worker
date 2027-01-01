FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LTX_MODEL_ID=diffusers/LTX-2.3-Distilled-Diffusers \
    LTX_FPS=24 \
    LTX_STEPS=8

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    python -c "import torch, torchvision; from diffusers import LTX2Pipeline; from diffusers.pipelines.ltx2.export_utils import encode_video; from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT, DISTILLED_SIGMA_VALUES; print('LTX2_IMPORT_OK', torch.__version__, torch.version.cuda)"

COPY handler.py .

CMD ["python", "-u", "handler.py"]
