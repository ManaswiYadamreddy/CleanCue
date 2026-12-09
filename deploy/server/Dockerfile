# Build from the repo root:   docker build -f deploy/server/Dockerfile -t face-restore .
# Run (weights folder on the host, GPU; optional TensorRT engines in ENGINE_ROOT):
#   docker run --gpus all -p 80:8000 -v /opt/bundle:/bundle:ro face-restore
# The live demo on Modal is built from this same file (deploy/modal_app.py, Image.from_dockerfile with RUN_AS=root,
# because Modal appends its own layers after this one).
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
ARG RUN_AS=app

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    BUNDLE_DIR=/bundle HOME=/tmp MPLCONFIGDIR=/tmp/mpl PYTHONPATH=/app BACKEND=auto
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY deploy/server/requirements.txt deploy/server/requirements-trt.txt /app/
# torch/torchvision are already in the base image; the constraint stops pip from replacing them
RUN python -c "import torch, torchvision; print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}')" > /tmp/constraints.txt \
    && pip install -r requirements.txt -c /tmp/constraints.txt \
    && pip install -r requirements-trt.txt -c /tmp/constraints.txt

COPY hqprompt /app/hqprompt
COPY deploy /app/deploy

RUN useradd -m app && chown -R app /app
USER ${RUN_AS}
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "deploy.server.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
