FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LTX_MODEL_ID=Lightricks/LTX-Video \
    LTX_FPS=24 \
    LTX_STEPS=20 \
    LTX_GUIDANCE=3.0

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    python -c "import torch, torchvision; from diffusers import LTXPipeline, LTXImageToVideoPipeline; print('IMPORT_OK', torch.__version__, torchvision.__version__, torch.version.cuda)"

COPY handler.py .

CMD ["python", "-u", "handler.py"]
