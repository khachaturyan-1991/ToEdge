# ==============================================================================
# ToEdge NXP Model Converter Dockerfile (ONNX -> SavedModel -> Quantized TFLite)
# ==============================================================================
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    libgl1 \
    libglib2.0-0 \
    protobuf-compiler \
    python3 \
    python3-dev \
    python3-pip \
    python3-venv \
    wget \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/bin/python

RUN python -m pip install --upgrade pip setuptools wheel && \
    python -m pip install \
    numpy \
    PyYAML \
    Pillow \
    psutil \
    onnx \
    onnxruntime \
    onnxsim \
    onnx_graphsurgeon \
    sng4onnx \
    sne4onnx \
    tf-keras \
    ai-edge-litert \
    onnx2tf \
    tensorflow && \
    onnx2tf -h >/dev/null

WORKDIR /workspace/cmon

CMD ["sleep", "infinity"]
