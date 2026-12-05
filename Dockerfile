# UNBUILT. Written from public sources only; never built or run (the conversion environment has no Docker and no GPU). Treat every
# line below as a plan to verify, not a tested image. What is and is not known is in the README ("Not built or run").
#
# GRPO finetuning of ProteinMPNN with a Protenix co-folding reward. The reward shells out to Protenix's own runner
# (`python3 /home/ubuntu/Protenix/runner/inference.py`, bettermpnn/environment/protenix.py), so this image is a Protenix image plus
# the bettermpnn package, the ProteinMPNN starting weights, and Protenix's weights and reference data baked at build time.
#
# Protenix: bytedance/Protenix tag v2.0.0 = commit 2475421477ab414b571149ad4a875c390ff8a35d (Apache-2.0, code and weights), which is
# the commit the built-in platform's protenix image was built from. The built-in bettermpnn image is `FROM ... protenix:5.0.0-patched`
# (a private registry image); what "-patched" changes over the plain 5.0.0 build is NOT known to this repo, and the built-in image's
# frozen transitive pins (constraints.txt) are not reproduced here: torch and the packages below are pinned to Protenix's own
# requirements.txt at that tag. A reward computed here may therefore differ from the built-in tool's.
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git wget curl ca-certificates software-properties-common \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y --no-install-recommends python3.11 python3.11-dev python3.11-distutils \
    && rm -rf /var/lib/apt/lists/*
RUN curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py \
    && python3.11 /tmp/get-pip.py "pip==26.0.1" "wheel==0.46.3" && rm -f /tmp/get-pip.py \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && printf '#!/bin/bash\nexec python3 -m pip "$@"\n' > /usr/local/bin/pip3 && chmod +x /usr/local/bin/pip3

# --- Protenix at the pinned commit, where bettermpnn/environment/protenix.py looks for it ---------------------------------------
WORKDIR /home/ubuntu
RUN git clone https://github.com/bytedance/Protenix.git /home/ubuntu/Protenix \
    && git -C /home/ubuntu/Protenix checkout 2475421477ab414b571149ad4a875c390ff8a35d
WORKDIR /home/ubuntu/Protenix
# cu128 wheels (the first build with Blackwell kernels; also fine on T4/L4/L40S) live only on the PyTorch index.
RUN python3 -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 torchaudio==2.7.1+cu128 \
        --index-url https://download.pytorch.org/whl/cu128
RUN python3 -m pip install -e .
ENV PYTHONPATH=/home/ubuntu/Protenix

# --- Protenix weights and reference data, baked (the runtime has no network) ---------------------------------------------------
# URLs are from Protenix's own source at the pinned commit (protenix/web_service/dependency_url.py, runner/template_search.py,
# scripts/database/download_protenix_data.sh). Sizes were read from the CDN's Content-Length on 2026-12-01 and are asserted so a
# truncated or replaced object fails the build; no sha256 is pinned because the checkpoint is 1.4 GB and was not downloaded.
# Only the checkpoint, common.tar.gz and ONE file of search_database are fetched: the full search_database.tar.gz is 30.7 GB.
ENV BETTERMPNN_PROTENIX_DATA=/opt/protenix_data
RUN set -eux; d=/opt/protenix_data; mkdir -p $d/checkpoint $d/search_database; base=https://protenix.tos-cn-beijing.volces.com; \
    wget -q -O $d/checkpoint/protenix_base_20250630_v1.0.0.pt $base/checkpoint/protenix_base_20250630_v1.0.0.pt; \
    test "$(stat -c%s $d/checkpoint/protenix_base_20250630_v1.0.0.pt)" -eq 1475945945; \
    wget -q -O /tmp/common.tar.gz $base/common.tar.gz; test "$(stat -c%s /tmp/common.tar.gz)" -eq 475085654; \
    tar -xzf /tmp/common.tar.gz -C $d && rm /tmp/common.tar.gz; \
    test "$(stat -c%s $d/common/components.cif)" -eq 490777362; \
    wget -q -O $d/search_database/pdb_seqres_2022_09_28.fasta $base/search_database/pdb_seqres_2022_09_28.fasta; \
    test "$(stat -c%s $d/search_database/pdb_seqres_2022_09_28.fasta)" -eq 232899463

# Protenix JIT-compiles its fused layer norm on first use; compile it now (nvcc cross-compiles, no GPU needed).
RUN TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;12.0" python3 -c "from protenix.model.layer_norm import FusedLayerNorm; print('fused layernorm built')"

# --- ProteinMPNN's published vanilla weights: the policy the GRPO run starts from -----------------------------------------------
# dauparas/ProteinMPNN (MIT) at a pinned commit; 6,681,301 bytes. (The built-in image copies the same published file from a
# private bucket; byte equality with that copy cannot be checked from here.)
ENV BETTERMPNN_MPNN_WEIGHTS=/opt/bettermpnn/weights/vanilla/v_48_020.pt
RUN mkdir -p /opt/bettermpnn/weights/vanilla \
    && wget -q -O $BETTERMPNN_MPNN_WEIGHTS https://github.com/dauparas/ProteinMPNN/raw/8907e6671bfbfc92303b5f79c4b5e6ce47cdef57/vanilla_model_weights/v_48_020.pt \
    && echo "c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd  $BETTERMPNN_MPNN_WEIGHTS" | sha256sum -c -

# --- the SDK (pinned commit tarball: PyPI 0.7.1 lacks tm.log_dataset) and the repo's own light dependencies -------------------------
# biotite, matplotlib and pyyaml are already installed by Protenix's requirements; --no-deps keeps torch where Protenix pinned it.
RUN python3 -m pip install --no-deps pyyaml biotite matplotlib \
    && python3 -m pip install https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz

WORKDIR /app
COPY . /app
RUN python3 -c "import torch, tamarind, yaml, biotite; print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
    && python3 -c "import sys; sys.path.insert(0, '/app'); import bettermpnn, bettermpnn_job; from bettermpnn.environment import build_environment; print('bettermpnn ok')" \
    && test -f /home/ubuntu/Protenix/runner/inference.py
