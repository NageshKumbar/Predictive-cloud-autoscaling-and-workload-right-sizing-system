# syntax=docker/dockerfile:1
FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# CPU-only PyTorch first (avoids pulling multi-GB CUDA wheels), then the rest of the pins.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
 && pip install -r requirements.txt

COPY common/ common/
COPY data_pipeline/ data_pipeline/
COPY ml_engine/ ml_engine/
COPY control_plane/ control_plane/
COPY dashboard/ dashboard/

# Optionally train at build time so the image ships with weights:
#   docker build --build-arg PRETRAIN=true -t predictive-autoscaler:latest .
ARG PRETRAIN=false
RUN mkdir -p ml_engine/artifacts \
 && if [ "$PRETRAIN" = "true" ]; then python -m ml_engine.train --epochs 25; fi

RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home /app app \
 && chown -R app:app /app
USER 10001

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "control_plane.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
