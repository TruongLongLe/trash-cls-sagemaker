"""Web server suy luận cho SageMaker (Endpoint và Batch Transform).

SageMaker chạy container với đối số "serve" và gửi request tới cổng 8080:
    GET  /ping         -> 200 khi model đã sẵn sàng
    POST /invocations  -> body là ảnh (JPEG/PNG), trả về JSON:
        {"label": "metal", "confidence": 0.97, "probs": {"cardboard": 0.01, ...}}

Model đọc từ /opt/ml/model (SageMaker giải nén model.tar.gz của Training Job vào đây):
    model.pth    trọng số tốt nhất theo val
    config.json  danh sách lớp, kiểu head, kích thước ảnh, mean/std
Ảnh lỗi hoặc không đọc được -> HTTP 400 (để CloudWatch đếm vào Invocation4XXErrors).
"""
import io
import json
import os
import time
from pathlib import Path

import torch
from flask import Flask, Response, request
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from model import build_model

MODEL_DIR = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
# Mỗi worker gunicorn dùng số luồng CPU cố định để các worker không tranh nhau
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))


def load_model(model_dir):
    config = json.loads((model_dir / "config.json").read_text())
    model = build_model(num_classes=len(config["classes"]), head=config.get("head", "linear"),
                        freeze="none", pretrained=False)
    state = torch.load(model_dir / "model.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(config.get("img_size", 224)),
        transforms.ToTensor(),
        transforms.Normalize(config["mean"], config["std"]),
    ])
    return model, tf, config["classes"]


t0 = time.time()
MODEL, TRANSFORM, CLASSES = load_model(MODEL_DIR)
print(f"Đã nạp model ({len(CLASSES)} lớp: {CLASSES}) trong {time.time() - t0:.1f}s", flush=True)

app = Flask(__name__)


def json_response(obj, status=200):
    return Response(json.dumps(obj, ensure_ascii=False), status=status, mimetype="application/json")


@app.route("/ping", methods=["GET"])
def ping():
    return Response("ok", status=200)


@app.route("/invocations", methods=["POST"])
def invocations():
    data = request.get_data()
    if not data:
        return json_response({"error": "body rỗng, cần gửi ảnh JPEG/PNG"}, 400)
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        img = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as e:
        return json_response({"error": f"không đọc được ảnh: {e.__class__.__name__}"}, 400)

    with torch.inference_mode():
        probs = torch.softmax(MODEL(TRANSFORM(img).unsqueeze(0)), dim=1)[0]
    idx = int(probs.argmax())
    return json_response({
        "label": CLASSES[idx],
        "confidence": round(float(probs[idx]), 4),
        "probs": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
    })
