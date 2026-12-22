"""Điểm vào của container: SageMaker gọi `<image> train` hoặc `<image> serve`.

train -> chạy train.py (giữ nguyên như tuần 2)
serve -> chạy gunicorn + serve.py trên cổng 8080 (Endpoint, Batch Transform)
"""
import os
import sys

mode = sys.argv[1] if len(sys.argv) > 1 else "train"

if mode == "serve":
    workers = os.environ.get("SERVE_WORKERS", "2")  # ml.m5.large có 2 vCPU -> 2 worker
    # Gọi gunicorn qua "python -m" để chạy được cả trong image distroless (không có shell)
    os.execv(sys.executable, [sys.executable, "-m", "gunicorn", "--chdir", "/opt/program",
                           "--bind", "0.0.0.0:8080", "--workers", workers,
                           "--timeout", "60", "--access-logfile", "-", "serve:app"])
else:
    os.execvp(sys.executable, [sys.executable, "/opt/program/train.py", *sys.argv[1:]])
