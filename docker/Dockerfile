# Image huấn luyện cho SageMaker (Bring Your Own Container) - đề tài phân loại rác TrashNet
# Build từ thư mục gốc của repo:
#   docker build -f docker/Dockerfile -t trash-train .
FROM python:3.11-slim

# Không ghi file .pyc, in log ra ngay (để CloudWatch Logs nhận đủ dòng),
# và cố định chỗ lưu trọng số pretrained bên trong image.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/opt/torch

# PyTorch bản CPU (instance ml.m5.xlarge không có GPU), nhẹ hơn nhiều so với bản CUDA
RUN pip install --no-cache-dir \
        torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cpu

# Tải sẵn trọng số ResNet18 ImageNet vào image để Training Job không cần tải lại
RUN python -c "from torchvision.models import resnet18, ResNet18_Weights; resnet18(weights=ResNet18_Weights.DEFAULT)"

# Code huấn luyện
COPY src/ /opt/program/
WORKDIR /opt/program

# SageMaker chạy: docker run <image> train  -> train.py tự bỏ qua đối số "train"
ENTRYPOINT ["python", "/opt/program/train.py"]
