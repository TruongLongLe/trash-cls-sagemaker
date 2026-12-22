# Image v2 cho SageMaker (Bring Your Own Container) - đề tài phân loại rác TrashNet
# Một image dùng cho cả huấn luyện (train) và suy luận (serve: Endpoint, Batch Transform).
# Build từ thư mục gốc của repo:
#   docker build -f docker/Dockerfile -t trash-train:v2 .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/opt/torch

# v2: cập nhật các gói hệ điều hành để vá lỗ hổng mà scan v1 báo (openssl, glibc, ...)
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# PyTorch bản CPU (instance không có GPU)
RUN pip install --no-cache-dir \
        torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cpu

# Web server cho suy luận
RUN pip install --no-cache-dir flask==3.1.3 gunicorn==27.0.1

# Tải sẵn trọng số ResNet18 ImageNet để Training Job chạy được khi không có Internet
RUN python -c "from torchvision.models import resnet18, ResNet18_Weights; resnet18(weights=ResNet18_Weights.DEFAULT)"

COPY src/ /opt/program/
WORKDIR /opt/program

# SageMaker chạy: docker run <image> train   hoặc   docker run <image> serve
ENTRYPOINT ["python", "/opt/program/entrypoint.py"]
