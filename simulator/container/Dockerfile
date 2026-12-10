FROM nvcr.io/nvidia/cuda:11.8.0-devel-ubuntu22.04@sha256:60eda04ab6790aa76d73bf0df245b361eabc6d8f7b6f6cf9846c70f399b9a1eb AS cuda118
FROM nvcr.io/nvidia/isaac-sim:4.5.0@sha256:c2f47dc82a7714af08d3766efe80ac9d084c2b37b5d0dfbd074797ec56390fc7
USER root
COPY --from=cuda118 /usr/local/cuda-11.8 /usr/local/cuda-11.8
ENV CUDA_HOME=/usr/local/cuda-11.8 \
    TORCH_CUDA_ARCH_LIST=8.9 \
    PYTHONPATH=/isaac-sim/extscache/omni.kit.pip_archive-0.0.0+d02c707b.lx64.cp310/pip_prebundle
ENV PATH=/usr/local/cuda-11.8/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:${LD_LIBRARY_PATH}
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake git git-lfs ninja-build patch && \
    rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch v2.1.1 https://github.com/isaac-sim/IsaacLab.git /opt/IsaacLab && \
    test "$(git -C /opt/IsaacLab rev-parse HEAD)" = "90b79bb2d44feb8d833f260f2bf37da3487180ba" && \
    ln -sfn /isaac-sim /opt/IsaacLab/_isaac_sim && \
    /isaac-sim/python.sh -m pip install --no-cache-dir "setuptools<80" wheel && \
    /isaac-sim/python.sh -m pip install --no-cache-dir --no-build-isolation flatdict==4.0.1 && \
    /isaac-sim/python.sh -m pip install --no-cache-dir -e /opt/IsaacLab/source/isaaclab
RUN /isaac-sim/python.sh -m pip install --no-cache-dir h5py==3.11.0 transforms3d==0.4.2 \
        decorator==5.1.1 pyyaml==6.0.2 tqdm==4.66.5 imageio==2.34.2 imageio-ffmpeg==0.5.1 \
        tomli wheel ninja setuptools-scm
RUN --mount=type=bind,source=.,target=/build-inputs,readonly \
    GIT_LFS_SKIP_SMUDGE=1 git clone --branch v0.7.6 --depth 1 https://github.com/NVlabs/curobo.git /opt/curobo && \
    cd /opt/curobo && test "$(git rev-parse HEAD)" = "2fbffc35225398cf9d5f382804faa9de2608753b" && \
    mkdir -p .git/lfs/objects && \
    if [ -d /build-inputs/curobo-lfs ]; then cp -a /build-inputs/curobo-lfs/. .git/lfs/objects/; fi && \
    git lfs pull && git lfs fsck && \
    /isaac-sim/python.sh -m pip install --no-cache-dir --no-build-isolation -e '.[isaacsim]'
RUN /isaac-sim/python.sh -m pip install --no-cache-dir --no-deps \
        --find-links https://data.pyg.org/whl/torch-2.5.0+cu118.html \
        svgwrite==1.4.3 pyparsing==3.1.4 wildmeshing==0.4.1 torch-scatter==2.1.2+pt25cu118 \
        scikit-learn==1.5.2 joblib==1.4.2 threadpoolctl==3.5.0 && \
    /isaac-sim/python.sh -c "import torch, torch_scatter, curobo; assert torch.__version__.split('+')[0] == '2.5.1' and torch.version.cuda == '11.8'" && \
    mkdir -p /phase-native/bin
WORKDIR /workspace/UniVTAC
