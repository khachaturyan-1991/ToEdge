# ==============================================================================
# ToEdge DEEPX (dx-com / DXNN) Worker Dockerfile
# ==============================================================================
FROM --platform=linux/amd64 ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    python3-dev \
    build-essential \
    ca-certificates \
    curl \
    git \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

ARG DX_COM_VERSION="2.1.0"
RUN python3 -m venv /opt/deepx/venv-dx-compiler && \
    /opt/deepx/venv-dx-compiler/bin/pip install --no-cache-dir --upgrade "pip>=26.2" "setuptools==75.8.0" wheel && \
    /opt/deepx/venv-dx-compiler/bin/pip install --no-cache-dir \
        "dx-com==${DX_COM_VERSION}" \
        "PyYAML==6.0.4" \
        "numpy==1.26.4" \
        "onnx==1.17.0" \
        "Pillow==11.1.0" && \
    /opt/deepx/venv-dx-compiler/bin/python -m pip check && \
    if [ -x /opt/deepx/venv-dx-compiler/bin/dxcom ]; then \
        ln -sf /opt/deepx/venv-dx-compiler/bin/dxcom /usr/local/bin/dxcom; \
    fi

ENV PATH="/opt/deepx/venv-dx-compiler/bin:/usr/local/bin:$PATH"
LABEL toedge.sdk="deepx" toedge.sdk_version="${DX_COM_VERSION}"

RUN mkdir -p /workspace/cmon

WORKDIR /workspace/cmon

CMD ["sleep", "infinity"]
