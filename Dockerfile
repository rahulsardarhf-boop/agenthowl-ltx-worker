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
    python -c "import torch, torchvision; from diffusers import LTX2Pipeline, LTX2ConditionPipeline; from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition; from diffusers.pipelines.ltx2 import utils as ltx2_utils; print('LTX2_I2V_IMPORT_OK', torch.__version__, torch.version.cuda, hasattr(ltx2_utils, 'DISTILLED_SIGMA_VALUES'))"

COPY handler.py .

CMD ["python", "-u", "handler.py"]
