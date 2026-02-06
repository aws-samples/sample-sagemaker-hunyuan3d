# SageMaker-compatible Docker image for Hunyuan3D-2.1
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

LABEL name="hunyuan3d21-sagemaker" \
      description="Hunyuan3D-2.1 model for SageMaker Async Inference"

# Create workspace
RUN mkdir -p /workspace
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y build-essential git wget vim libegl1-mesa-dev libglib2.0-0 unzip git-lfs

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    pkg-config libglvnd0 libgl1 libglx0 libegl1 libgles2 libglvnd-dev \
    libgl1-mesa-dev libegl1-mesa-dev libgles2-mesa-dev cmake curl mesa-utils-extra libxrender1

RUN apt-get install -y libeigen3-dev python3-dev python3-setuptools libcgal-dev

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV LD_LIBRARY_PATH=/usr/lib64:$LD_LIBRARY_PATH
ENV PYOPENGL_PLATFORM=egl

# Set CUDA environment variables (must be separate to reference CUDA_HOME)
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
ENV TORCH_CUDA_ARCH_LIST="6.0;6.1;7.0;7.5;8.0;8.6;8.9;9.0"

# Install Miniconda
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && \
    chmod +x Miniconda3-latest-Linux-x86_64.sh && \
    ./Miniconda3-latest-Linux-x86_64.sh -b -p /workspace/miniconda3 && \
    rm Miniconda3-latest-Linux-x86_64.sh

ENV PATH="/workspace/miniconda3/bin:${PATH}"

# Initialize conda
RUN conda init bash

# Accept Anaconda TOS for required channels
RUN conda tos accept --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --channel https://repo.anaconda.com/pkgs/r

# Create conda environment
RUN conda create -n hunyuan3d21 python=3.11 && echo "source activate hunyuan3d21" > ~/.bashrc
ENV PATH="/workspace/miniconda3/envs/hunyuan3d21/bin:${PATH}"

# Set conda to always auto-approve
RUN conda config --set always_yes true

RUN conda install Ninja
RUN conda install cuda -c nvidia/label/cuda-12.4.1 -y

# Update libstdcxx-ng to fix compatibility issues
RUN conda install -c conda-forge libstdcxx-ng -y

# Install PyTorch with CUDA support
RUN pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# Clone Hunyuan3D-2.1 repository and pin to specific commit
# NOTE: For production, consider vendoring the code and using COPY instead
RUN git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git /workspace/Hunyuan3D-2.1 && \
    cd /workspace/Hunyuan3D-2.1 && \
    git checkout 82920d643c0dc2f7bfd7255f45f62d386edfe60c

# Copy python dependencies with fixes
COPY requirements.txt /workspace/Hunyuan3D-2.1/requirements.txt

# Install Python dependencies
RUN pip install -r /workspace/Hunyuan3D-2.1/requirements.txt

# Install Flask and gunicorn for SageMaker serving
RUN pip install flask gunicorn gevent boto3==1.40.45

# Install custom_rasterizer
RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint/custom_rasterizer && \
    export TORCH_CUDA_ARCH_LIST="6.0;6.1;7.0;7.5;8.0;8.6;8.9;9.0" && \
    export CUDA_NVCC_FLAGS="-allow-unsupported-compiler" && \
    pip install -e . --no-build-isolation

# Install DifferentiableRenderer
RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint/DifferentiableRenderer && \
    bash compile_mesh_painter.sh

# Download RealESRGAN model for texture upscaling
RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint && \
    mkdir -p ckpt && \
    wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth -P ckpt

# Modify config paths for SageMaker environment
RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint && \
    sed -i 's/self\.multiview_cfg_path = "cfgs\/hunyuan-paint-pbr\.yaml"/self.multiview_cfg_path = "hy3dpaint\/cfgs\/hunyuan-paint-pbr.yaml"/' textureGenPipeline.py

RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint/utils && \
    sed -i 's/custom_pipeline = config\.custom_pipeline/custom_pipeline = os.path.join(os.path.dirname(__file__),"..","hunyuanpaintpbr")/' multiview_utils.py

# Set global library paths
ENV LD_LIBRARY_PATH="/workspace/miniconda3/envs/hunyuan3d21/lib:${LD_LIBRARY_PATH}"

RUN apt-get install -y libxi6 libgconf-2-4 libxkbcommon-x11-0 libsm6 libxext6 libxrender-dev

# Activate conda environment by default
RUN echo "conda activate hunyuan3d21" >> ~/.bashrc
SHELL ["/bin/bash", "--login", "-c"]

# Create SageMaker directory structure
RUN mkdir -p /opt/ml/model /opt/program /workspace/Hunyuan3D-2.1/gradio_cache /workspace/Hunyuan3D-2.1/sagemaker

# Copy custom files (override originals for SageMaker compatibility)
COPY serve.py /workspace/Hunyuan3D-2.1/sagemaker/serve.py
COPY model_worker.py /workspace/Hunyuan3D-2.1/model_worker.py
COPY api_models.py /workspace/Hunyuan3D-2.1/api_models.py
RUN chmod +x /workspace/Hunyuan3D-2.1/sagemaker/serve.py

# Cleanup
RUN rm -f /workspace/*.zip && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/Hunyuan3D-2.1

# SageMaker environment variables
ENV SAGEMAKER_BIND_TO_PORT=8080
ENV SAGEMAKER_PROGRAM=serve.py

# Entrypoint for SageMaker
ENTRYPOINT ["python", "/workspace/Hunyuan3D-2.1/sagemaker/serve.py"]
