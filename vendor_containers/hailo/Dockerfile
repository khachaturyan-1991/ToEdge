# Optional GPU host requirements: NVIDIA driver 555+, CUDA 12.5.1, cuDNN 9.10
# Example GPU build: --build-arg BASE_IMAGE=nvidia/cuda:12.5.1-cudnn-runtime-ubuntu22.04
ARG BASE_IMAGE=ubuntu:22.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:${PATH}"
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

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
    && python -m pip install --no-cache-dir --upgrade "pip>=26.2" setuptools wheel

ARG HAILO_WHL=hailo_dataflow_compiler-5.3.0-py3-none-linux_x86_64.whl

COPY ${HAILO_WHL} /tmp/${HAILO_WHL}

RUN python -m pip install --no-cache-dir "/tmp/${HAILO_WHL}" \
    && rm -f "/tmp/${HAILO_WHL}" \
    && python -m pip check

RUN mkdir -p /workspace/cmon && ln -sfn /workspace/cmon /cmon

WORKDIR /workspace/cmon

CMD ["sleep", "infinity"]
