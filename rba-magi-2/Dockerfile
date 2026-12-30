# MAGI-2 inference image — dependencies only, mount code at runtime.
# The base image provides PyTorch 2.9 and flash-attn 2.7.4.
FROM nvcr.io/nvidia/pytorch:25.10-py3

ARG PIP_INDEX_URL=https://pypi.org/simple

# NVLink SHARP (NVLS) reserves extra GPU memory for every NCCL communicator; the memory figures in the README are
# measured with it off.
ENV PIP_INDEX_URL=${PIP_INDEX_URL} \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTORCH_ALLOC_CONF=expandable_segments:True \
    NCCL_ALGO=^NVLS \
    NCCL_NVLS_ENABLE=0

WORKDIR /workspace

RUN apt-get -qq update && \
    DEBIAN_FRONTEND=noninteractive apt-get -qq install -y --no-install-recommends \
    ca-certificates git ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# MAGI-2 Python deps; torch and flash-attn come with the base image.
COPY requirements.txt /tmp/magi2-requirements.txt
RUN grep -vE '^(torch|torchvision|torchaudio|flash-attn)([=<>]|$)' /tmp/magi2-requirements.txt \
    > /tmp/magi2-requirements-base-image.txt && \
    pip install -r /tmp/magi2-requirements-base-image.txt && \
    rm /tmp/magi2-requirements*.txt

# bf16 Conv3d runs out of memory / slows down with PyTorch 2.9 and cuDNN < 9.15 (the VAEs are Conv3d stacks):
# https://github.com/pytorch/pytorch/issues/166790, https://github.com/pytorch/pytorch/issues/166643
# The newer cuDNN wheel replaces the system copy PyTorch links against.
RUN pip install --no-deps "nvidia-cudnn-cu13>=9.15" && \
    CUDNN_LIB="$(python -c 'import nvidia.cudnn as m; print(m.__path__[0])')/lib" && \
    SYSTEM_LIB="/usr/lib/$(uname -m)-linux-gnu" && \
    rm -f "${SYSTEM_LIB}"/libcudnn* && \
    cp -P "${CUDNN_LIB}"/libcudnn* "${SYSTEM_LIB}"/ && \
    ldconfig && \
    python -c 'import torch; v = torch.backends.cudnn.version(); assert v >= 91500, v; print("cuDNN", v)'

# Code is NOT baked into the image — mount it at runtime:
#   docker run --gpus all -v /path/to/MAGI-2:/workspace ...
# See README.md for details.

ARG BUILD_INFO=unknown
RUN printf '%s\n' "${BUILD_INFO}" > /etc/magi2-build-info

CMD ["bash"]
