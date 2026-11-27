FROM python:3.10-slim-bookworm AS python310

FROM ubuntu:24.04
COPY --from=python310 /usr/local /usr/local

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}"

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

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

ARG QAIRT_ZIP
ARG QAIRT_SHA256=""

COPY ${QAIRT_ZIP} /tmp/qairt.zip
RUN if [ -n "${QAIRT_SHA256}" ]; then echo "${QAIRT_SHA256}  /tmp/qairt.zip" | sha256sum -c -; fi \
    && mkdir -p /opt/qairt \
    && unzip -q /tmp/qairt.zip -d /opt/qairt \
    && rm /tmp/qairt.zip \
    && sdk_env=$(find /opt/qairt -type f -path "*/bin/envsetup.sh" -print -quit) \
    && test -n "$sdk_env" \
    && dirname "$(dirname "$sdk_env")" > /etc/qairt-sdk-root

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpython3.12 libexpat1 libffi8 libssl3t64 libsqlite3-0 libbz2-1.0 \
    liblzma5 zlib1g libreadline8t64 libgomp1 libgl1 rename \
    && rm -rf /var/lib/apt/lists/*

RUN /usr/local/bin/python3.10 -m venv /opt/venv \
    && python -m pip install --upgrade "pip>=26.2" "setuptools==80.9.0" wheel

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

RUN source /etc/profile.d/qairt-env.sh \
    && qnn-onnx-converter --help >/dev/null \
    && qnn-model-lib-generator --help >/dev/null \
    && qnn-context-binary-generator --help >/dev/null
