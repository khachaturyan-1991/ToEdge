FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    build-essential \
    cmake \
    git \
    wget \
    curl \
    vim \
    unzip \
    rsync \
    ca-certificates \
    python3.10 \
    python3.10-venv \
    python3.10-dev \
    python3-pip \
    python3-tk \
    graphviz \
    libgraphviz-dev \
    protobuf-compiler \
    libprotobuf-dev \
    pkg-config \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3.10 -m venv /opt/venv \
    && python -m pip install --no-cache-dir --upgrade pip setuptools wheel

COPY hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl /tmp/

RUN python -m pip install --no-cache-dir /tmp/hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl \
    && rm -f /tmp/hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl

RUN mkdir -p /workspace/cmon && ln -sfn /workspace/cmon /cmon

WORKDIR /workspace/cmon

CMD ["sleep", "infinity"]
