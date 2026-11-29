# ==============================================================================
# ToEdge ONNX Utilities & Simplifier Dockerfile (onnx + onnxsim)
# ==============================================================================
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade "pip>=26.2" "setuptools==75.8.0" wheel && \
    python -m pip install \
    "numpy==1.26.4" \
    "onnx==1.17.0" \
    "onnxsim==0.4.36" && \
    python -m pip check

COPY cmon/app/ /opt/onnx_profiler/app/

WORKDIR /workspace/cmon

CMD ["sleep", "infinity"]
