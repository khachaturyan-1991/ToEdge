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

ARG DX_VERSION=""
RUN curl -fsSL https://raw.githubusercontent.com/DEEPX-AI/dx-compiler/main/oneline-install.sh \
    | DX_INSTALL_DIR=/opt/deepx DX_BIN_DIR=/usr/local/bin DX_VERSION="${DX_VERSION}" sh || \
    (python3 -m venv /opt/deepx/venv-dx-compiler && \
     /opt/deepx/venv-dx-compiler/bin/pip install --upgrade pip setuptools wheel && \
     if [ -n "${DX_VERSION}" ]; then \
         /opt/deepx/venv-dx-compiler/bin/pip install "dx-com==${DX_VERSION}"; \
     else \
         /opt/deepx/venv-dx-compiler/bin/pip install dx-com; \
     fi && \
     if [ -x /opt/deepx/venv-dx-compiler/bin/dxcom ]; then \
         ln -sf /opt/deepx/venv-dx-compiler/bin/dxcom /usr/local/bin/dxcom; \
     fi)

ENV PATH="/opt/deepx/venv-dx-compiler/bin:/usr/local/bin:$PATH"

RUN pip install --no-cache-dir \
    PyYAML \
    numpy \
    onnx \
    Pillow

RUN mkdir -p /workspace/cmon

WORKDIR /workspace/cmon

CMD ["sleep", "infinity"]
