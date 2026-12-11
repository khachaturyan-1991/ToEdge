# ==============================================================================
# ToEdge ONNX Utilities, Simplifier & Quantization Sensitivity Dockerfile
# (onnx + onnxsim + onnxruntime + aimet-onnx)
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
    libgomp1 \
    protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade "pip>=26.2" "setuptools>=75.8.0" wheel && \
    python -m pip install \
    "PyYAML>=6.0" \
    "numpy>=1.26.4" \
    "onnx>=1.16.0" \
    "onnxsim>=0.4.36" \
    "onnxruntime>=1.18.0" \
    "aimet-onnx" && \
    python -m pip check && \
    python -c "import aimet_onnx, onnxruntime, onnxsim, yaml"

COPY cmon/app/ /opt/onnx_profiler/app/

WORKDIR /workspace/cmon

CMD ["sleep", "infinity"]
