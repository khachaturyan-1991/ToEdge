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

RUN python -m pip install --upgrade pip setuptools wheel && \
    python -m pip install \
    numpy \
    onnx \
    onnxsim

WORKDIR /workspace/cmon

CMD ["sleep", "infinity"]
