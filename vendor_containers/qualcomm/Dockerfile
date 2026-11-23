
FROM python:3.10-slim-bookworm AS python310
FROM ubuntu:24.04
COPY --from=python310 /usr/local /usr/local

ENV DEBIAN_FRONTEND=noninteractive
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# System dependencies
RUN apt-get update && apt-get install -y \
    python3.12 \
    python3.12-venv \
    python3-pip \
    build-essential \
    clang \
    cmake \
    make \
    unzip \
    curl \
    git \
    libstdc++6 \
    libc++-dev \
    libc++abi-dev \
    flatbuffers-compiler \
    libflatbuffers-dev \
    libllvm14t64 \
    && rm -rf /var/lib/apt/lists/*

# Download the public Qualcomm Community SDK (HTTP failures are fatal).
ARG QAIRT_VERSION=2.45.0.260326
ARG QAIRT_SHA256=""

RUN curl -fL --retry 3 \
    "https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/${QAIRT_VERSION}/v${QAIRT_VERSION}.zip" \
    -o /tmp/qairt.zip \
    && if [ -n "${QAIRT_SHA256}" ]; then echo "${QAIRT_SHA256}  /tmp/qairt.zip" | sha256sum -c -; fi

RUN mkdir -p /opt/qairt \
    && unzip -q /tmp/qairt.zip -d /opt/qairt \
    && rm /tmp/qairt.zip \
    && sdk_env=$(find /opt/qairt -type f \
        -path "*/bin/envsetup.sh" -print -quit) \
    && test -n "$sdk_env" \
    && test "$(basename "$(dirname "$(dirname "$sdk_env")")")" = "$QAIRT_VERSION" \
    && dirname "$(dirname "$sdk_env")" > /etc/qairt-sdk-root

# Python 3.10 is required by this release's native converter bindings.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpython3.12 libexpat1 libffi8 libssl3t64 libsqlite3-0 libbz2-1.0 \
    liblzma5 zlib1g libreadline8t64 libgomp1 libgl1 rename \
    && rm -rf /var/lib/apt/lists/*

# Create Python environment
RUN /usr/local/bin/python3.10 -m venv /opt/venv \
    && python -m pip install --upgrade pip "setuptools==80.9.0" wheel

# 2.45's checker rejects Noble and returns success without installing anything.
# Read its dependency table without executing or modifying the vendor script.
COPY install-qairt-deps.py /usr/local/bin/install-qairt-deps.py
RUN python /usr/local/bin/install-qairt-deps.py \
    && python -m pip check

COPY qairt-env.sh /etc/profile.d/qairt-env.sh
COPY qairt-entrypoint.sh /usr/local/bin/qairt-entrypoint
RUN chmod +x /usr/local/bin/qairt-entrypoint \
    && echo 'source /etc/profile.d/qairt-env.sh' >> /etc/bash.bashrc

WORKDIR /workspace/cmon
ENTRYPOINT ["/usr/local/bin/qairt-entrypoint"]
CMD ["sleep", "infinity"]

# Fail the build if native tools or Python imports cannot execute.
RUN source /etc/profile.d/qairt-env.sh \
    && qnn-onnx-converter --help >/dev/null \
    && qnn-model-lib-generator --help >/dev/null \
    && qnn-context-binary-generator --help >/dev/null
