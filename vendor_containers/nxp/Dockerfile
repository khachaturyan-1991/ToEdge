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

ARG EIQ_NEUTRON_SDK_VERSION="3.3.0"

RUN python -m pip install --upgrade "pip>=26.2" "setuptools==75.8.0" wheel && \
    python -m pip install \
    "numpy==1.26.4" \
    "PyYAML==6.0.4" \
    "Pillow==11.1.0" \
    "psutil==6.1.1" \
    "onnx==1.17.0" \
    "onnxruntime==1.20.1" \
    "onnxsim==0.4.36" \
    "onnx_graphsurgeon==0.5.5" \
    "sng4onnx==1.0.4" \
    "sne4onnx==1.0.13" \
    "tf-keras==2.18.0" \
    "ai-edge-litert==1.0.1" \
    "onnx2tf==1.26.3" \
    "tensorflow==2.18.0" && \
    python -m pip check && \
    onnx2tf -h >/dev/null

RUN python -m venv /opt/neutron/venv && \
    /opt/neutron/venv/bin/python -m pip install --upgrade "pip>=26.2" "setuptools==75.8.0" wheel && \
    /opt/neutron/venv/bin/python -m pip install \
        --index-url "https://eiq.nxp.com/repository/" \
        --extra-index-url "https://pypi.org/simple" \
        "eiq-neutron-sdk==${EIQ_NEUTRON_SDK_VERSION}" && \
    /opt/neutron/venv/bin/python -m pip check

RUN for cli in neutron_compiler tflite_profiler tflite_quantizer; do \
        if [ -x "/opt/neutron/venv/bin/${cli}" ]; then \
            ln -sf "/opt/neutron/venv/bin/${cli}" "/usr/local/bin/${cli}"; \
        fi; \
    done && \
    neutron_compiler --help && \
    neutron_compiler --show-targets

LABEL toedge.sdk="nxp" toedge.sdk_version="onnx2tf-1.26.3-tf-2.18.0-neutron-${EIQ_NEUTRON_SDK_VERSION}"

WORKDIR /workspace/cmon

CMD ["sleep", "infinity"]
