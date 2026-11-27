# ==============================================================================
# ToEdge Qualcomm AI Hub (qai-hub) Worker Dockerfile
# ==============================================================================
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

ARG QAIHUB_SDK_VERSION="0.28.0"
RUN python -m pip install --upgrade "pip>=26.2" "setuptools==75.8.0" wheel && \
    python -m pip install \
    "qai-hub==${QAIHUB_SDK_VERSION}" \
    "PyYAML==6.0.4" \
    "numpy==1.26.4" \
    "onnx==1.17.0" \
    "Pillow==11.1.0" && \
    python -m pip check

LABEL toedge.sdk="qaihub" toedge.sdk_version="${QAIHUB_SDK_VERSION}"

RUN mkdir -p /root/.qai_hub /workspace/cmon

WORKDIR /workspace/cmon

CMD ["sleep", "infinity"]
