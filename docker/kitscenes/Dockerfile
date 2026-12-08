# Training environment of the KITScenes port of StreamMapNet (and GlobalMapNet, which adds its rasterizer):
# Python 3.9, PyTorch 1.11 (CUDA 11.3), mmcv-full 1.7.0, mmdet 2.28.2, mmsegmentation 0.30.0, mmdet3d 1.0.0rc6
# (upstream, as StreamMapNet's README), NVIDIA DALI (img_decoder='dali') and the KITScenes API.
#
# Upstream StreamMapNet uses Python 3.8 / torch 1.9 / mmcv-full 1.6.0; the KITScenes API needs Python >= 3.9
# (numpy >= 1.22), hence this stack. numpy 1.23 keeps the np.int / np.float aliases the code base still uses.
#
# The image holds the environment only; the repository is mounted at run time (docs/kitscenes.md).
# The KITScenes packages are installed from their release tags: the API with its map extra (kitscenes[map] @ v0.2.0,
# KITSCENES_API_GIT = github.com/KIT-MRT/kitscenes) and kitscenes-mmdet3d (v0.2.0, KITSCENES_GIT = github.com/KITScenes).
# Another tag or branch: --build-arg KITSCENES_API_REF=... / KITSCENES_MMDET3D_REF=...; a local checkout or wheel:
# put it into the build context and pass KITSCENES_API_REQ / KITSCENES_MMDET3D_REQ (pip requirements), e.g.
#   docker build -t kitscenes-port/streammapnet:<commit> docker/kitscenes
#   docker build ... --build-arg KITSCENES_MMDET3D_REQ=/tmp/kitscenes-build/kitscenes_mmdet3d-0.2.0-py3-none-any.whl docker/kitscenes
FROM nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04

ARG KITSCENES_GIT=https://github.com/KITScenes
ARG KITSCENES_API_GIT=https://github.com/KIT-MRT/kitscenes.git
ARG KITSCENES_API_REF=v0.2.0
ARG KITSCENES_MMDET3D_REF=v0.2.0
ARG KITSCENES_API_REQ="kitscenes[map] @ git+${KITSCENES_API_GIT}@${KITSCENES_API_REF}"
ARG KITSCENES_MMDET3D_REQ="kitscenes-mmdet3d @ git+${KITSCENES_GIT}/kitscenes-mmdet3d.git@${KITSCENES_MMDET3D_REF}"
# GPU architectures the CUDA ops are compiled for (no GPU is visible during the build)
ARG TORCH_CUDA_ARCH_LIST="6.1;7.0;7.5;8.0;8.6+PTX"
# parallel compile jobs (keep the build's memory bounded)
ARG MAX_JOBS=8

ENV DEBIAN_FRONTEND=noninteractive
# python3.9-tk: tkinter for upstream code that imports turtle / tkinter (the port's own code does not)
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.9 python3.9-dev python3.9-venv python3.9-tk \
        git wget ca-certificates build-essential ninja-build \
        libglib2.0-0 libgl1 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Python 3.9 virtual environment as the default python / pip
RUN python3.9 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MAX_JOBS=${MAX_JOBS} \
    FORCE_CUDA=1
RUN pip install --upgrade "pip<24.1" "setuptools<70" wheel

RUN pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
# numpy pinned first so nothing below pulls numpy 2
RUN pip install numpy==1.23.5 yapf==0.40.1
RUN pip install mmcv-full==1.7.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html
RUN pip install mmdet==2.28.2 mmsegmentation==0.30.0

# mmdet3d 1.0.0rc6 from upstream (pure Python: its CUDA ops come prebuilt with mmcv-full)
RUN git clone --depth 1 --branch v1.0.0rc6 https://github.com/open-mmlab/mmdetection3d.git /opt/mmdetection3d
WORKDIR /opt/mmdetection3d
RUN pip install --no-build-isolation -v -e .

# StreamMapNet's requirements (requirements.txt: av2, nuscenes-devkit) and what its code imports
RUN pip install av2==0.2.1 nuscenes-devkit==1.1.11 prettytable tensorboard

# KITScenes API (reading the images; kitscenes[map] brings lanelet2 for map labels, unused by the training) and
# kitscenes-mmdet3d (the loaders and deferred decoding), from their tags
COPY . /tmp/kitscenes-build/
RUN pip install "${KITSCENES_API_REQ}" "${KITSCENES_MMDET3D_REQ}"

# NVIDIA DALI for img_decoder='dali' (camera JPEGs decoded on the GPU; the DALI build for CUDA 11 brings its own
# nvJPEG, independent of the CUDA 11.3 torch build)
RUN pip install --extra-index-url https://pypi.nvidia.com nvidia-dali-cuda110==1.50.0

# Dependency fixes for Python 3.9 + numpy 1.23 (mmdet3d 1.0.0rc6 pins numpy < 1.20, numba 0.53, networkx 2.2):
# numpy 1.23 (np.int / np.float aliases still present), shapely 1.8, numba with numpy 1.23 support, a networkx
# that imports on Python 3.9 (2.2 uses fractions.gcd), IPython (the code imports IPython.embed), a setuptools that
# still has distutils.version (torch 1.11's tensorboard writer)
RUN pip install numpy==1.23.5 shapely==1.8.5.post1 numba==0.56.4 networkx==2.5.1 "ipython<8.13" setuptools==59.5.0

# ImageNet weights of the configs' backbone (open-mmlab://detectron2/resnet50_caffe), so that a training needs no
# download (readable for any user)
ENV TORCH_HOME=/opt/torch_home
RUN python -c "from mmcv.runner.checkpoint import load_from_openmmlab; load_from_openmmlab('open-mmlab://detectron2/resnet50_caffe')" \
    && chmod -R a+rX /opt/torch_home

# check the stack once at build time
RUN python -c "import numpy, shapely, torch, mmcv, mmdet, mmseg, mmdet3d, kitscenes, nvidia.dali, av2, kitscenes_mmdet3d; \
assert numpy.__version__ == '1.23.5' and shapely.__version__.startswith('1.8'); \
assert mmdet3d.__version__ == '1.0.0rc6' and mmcv.__version__ == '1.7.0'; \
print('ok: torch', torch.__version__, 'mmcv', mmcv.__version__, 'mmdet', mmdet.__version__, 'mmdet3d', mmdet3d.__version__, \
      'kitscenes', kitscenes.__version__, 'kitscenes_mmdet3d', kitscenes_mmdet3d.__version__, 'dali', nvidia.dali.__version__)"

WORKDIR /workspace
CMD ["/bin/bash"]
