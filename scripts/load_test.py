#!/usr/bin/env python3
"""Load test SageMaker Endpoint: gửi ảnh test theo nhiều mức tải, đo độ trễ p50/p95/p99.

Mỗi mức tải (ảnh/phút) chạy trong --stage-seconds giây. Request được gửi đều đặn theo lịch
(open-loop), không đợi request trước xong, nên đo đúng độ trễ khi có nhiều request cùng lúc.
Ảnh lấy ngẫu nhiên từ 300 ảnh test trên S3, nên còn kiểm tra luôn độ chính xác khi chịu tải.

Kết quả: results/loadtest-<thời gian>/requests.csv (từng request) và summary.json
Sau khi chạy xong, đợi khoảng 2 phút rồi đọc số liệu CloudWatch (ModelLatency p50/p95, Invocations).

Ví dụ:
  python3 scripts/load_test.py                          # 60 -> 120 -> 300 ảnh/phút, mỗi mức 3 phút
  python3 scripts/load_test.py --rates 120 --stage-seconds 300
  python3 scripts/load_test.py --bad 20                 # gửi 20 "ảnh hỏng" để thử alarm lỗi 4xx
  python3 scripts/load_test.py --local-url http://localhost:8080/invocations   # thử với container trên máy
"""
import argparse
import csv
import json
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
from botocore.config import Config

REGION = "us-east-1"
BUCKET = "trash-cls-026262619349"
ENDPOINT = "trash-cls-endpoint"
VARIANT = "AllTraffic"


def parse_args():
    p = argparse.ArgumentParser(description="Load test endpoint trash-cls")
    p.add_argument("--rates", default="60,120,300", help="Các mức tải, đơn vị ảnh/phút")
    p.add_argument("--stage-seconds", type=int, default=180, help="Thời gian mỗi mức tải")
    p.add_argument("--images", type=int, default=300, help="Số ảnh test tải về để gửi")
    p.add_argument("--workers", type=int, default=32, help="Số luồng gửi tối đa")
    p.add_argument("--bad", type=int, default=0, help="Chỉ gửi N request ảnh hỏng (thử alarm)")
    p.add_argument("--cw-wait", type=int, default=120, help="Đợi bao lâu rồi đọc CloudWatch (0 = bỏ qua)")
    p.add_argument("--local-url", help="Gửi tới container chạy local thay vì Endpoint")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def make_sender(args):
    """Trả về hàm send(body) -> (status, json|None)."""
    if args.local_url:
        def send(body):
            req = urllib.request.Request(args.local_url, data=body, headers={"Content-Type": "image/jpeg"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, None
        return send

    # Tắt retry để đo đúng độ trễ thật của từng request
    rt = boto3.client("sagemaker-runtime", region_name=REGION,
                      config=Config(max_pool_connections=args.workers + 8,
                                    retries={"max_attempts": 1, "mode": "standard"}))

    def send(body):
        try:
            r = rt.invoke_endpoint(EndpointName=ENDPOINT, ContentType="image/jpeg", Body=body)
            return 200, json.loads(r["Body"].read())
        except rt.exceptions.ModelError as e:   # container trả 4xx/5xx
            return e.response.get("OriginalStatusCode", 500), None
        except Exception as e:  # lỗi khác (throttling, mạng...)
            return getattr(e, "response", {}).get("ResponseMetadata", {}).get("HTTPStatusCode", 599), None
    return send


def load_images(n, seed):
    s3 = boto3.client("s3", region_name=REGION)
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix="dataset/test/"):
        keys += [o["Key"] for o in page.get("Contents", []) if o["Key"].endswith(".jpg")]
    random.Random(seed).shuffle(keys)
    keys = keys[:n]
    print(f"Tải {len(keys)} ảnh test từ S3...", flush=True)
    with ThreadPoolExecutor(16) as ex:
        bodies = list(ex.map(lambda k: s3.get_object(Bucket=BUCKET, Key=k)["Body"].read(), keys))
    return [(k.split("/")[-2], k.split("/")[-1], b) for k, b in zip(keys, bodies)]


def pct(values, q):
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, max(0, round(q / 100 * len(v)) - 1))]


def run_stage(rate, seconds, images, send, workers, rng):
    interval = 60.0 / rate
    n = int(seconds / interval)
    rows, lock = [], threading.Lock()

    def one(i, item):
        cls, fname, body = item
        t = time.perf_counter()
        status, out = send(body)
        lat = (time.perf_counter() - t) * 1000
        with lock:
            rows.append({"rate_per_min": rate, "i": i, "file": fname, "true": cls,
                         "pred": (out or {}).get("label", ""), "status": status,
                         "latency_ms": round(lat, 1),
                         "sent_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds")})

    print(f"\n== Mức {rate} ảnh/phút trong {seconds}s ({n} request) ==", flush=True)
    start = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        for i in range(n):
            delay = start + i * interval - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            ex.submit(one, i, rng.choice(images))
            if (i + 1) % max(1, n // 6) == 0:
                print(f"  đã gửi {i + 1}/{n}", flush=True)
    wall = time.perf_counter() - start
    ok = [r for r in rows if r["status"] == 200]
    lat = [r["latency_ms"] for r in ok]
    s = {"rate_target_per_min": rate, "sent": len(rows), "ok": len(ok), "errors": len(rows) - len(ok),
         "achieved_per_min": round(len(rows) / wall * 60, 1),
         "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95), "p99_ms": pct(lat, 99),
         "mean_ms": round(statistics.mean(lat), 1) if lat else None, "max_ms": max(lat) if lat else None,
         "accuracy": round(sum(r["pred"] == r["true"] for r in ok) / len(ok), 4) if ok else None}
    return rows, s


def cloudwatch_summary(start, end):
    cw = boto3.client("cloudwatch", region_name=REGION)
    dims = [{"Name": "EndpointName", "Value": ENDPOINT}, {"Name": "VariantName", "Value": VARIANT}]

    def q(id_, metric, stat):
        return {"Id": id_, "MetricStat": {"Metric": {"Namespace": "AWS/SageMaker", "MetricName": metric,
                                                     "Dimensions": dims}, "Period": 60, "Stat": stat}}
    res = cw.get_metric_data(MetricDataQueries=[q("inv", "Invocations", "Sum"),
                                                q("p50", "ModelLatency", "p50"),
                                                q("p95", "ModelLatency", "p95"),
                                                q("e4", "Invocation4XXErrors", "Sum"),
                                                q("e5", "Invocation5XXErrors", "Sum")],
                             StartTime=start, EndTime=end, ScanBy="TimestampAscending")
    series = {r["Id"]: dict(zip(r["Timestamps"], r["Values"])) for r in res["MetricDataResults"]}
    times = sorted(set().union(*[set(v) for v in series.values()]))
    print("\nCloudWatch theo từng phút (ModelLatency đổi sang ms):")
    print(f"{'phút (UTC)':<12}{'request':>9}{'p50 ms':>9}{'p95 ms':>9}{'4xx':>6}{'5xx':>6}")
    table = []
    for t in times:
        g = lambda k, d=1: series.get(k, {}).get(t)
        row = {"minute": t.strftime("%H:%M"), "invocations": g("inv"),
               "p50_ms": round(g("p50") / 1000, 1) if g("p50") is not None else None,
               "p95_ms": round(g("p95") / 1000, 1) if g("p95") is not None else None,
               "err4xx": g("e4"), "err5xx": g("e5")}
        table.append(row)
        print(f"{row['minute']:<12}{(row['invocations'] or 0):>9.0f}{str(row['p50_ms']):>9}"
              f"{str(row['p95_ms']):>9}{(row['err4xx'] or 0):>6.0f}{(row['err5xx'] or 0):>6.0f}")
    return table


def main():
    args = parse_args()
    send = make_sender(args)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path("results") / f"loadtest-{stamp}"

    if args.bad:
        print(f"Gửi {args.bad} request ảnh hỏng tới {args.local_url or ENDPOINT}...")
        codes = [send(b"day khong phai anh " + str(i).encode())[0] for i in range(args.bad)]
        print("Mã trả về:", {c: codes.count(c) for c in sorted(set(codes))})
        print("Alarm trash-ep-4xx-errors sẽ chuyển sang ALARM sau khoảng 1-3 phút (xem CloudWatch > Alarms)")
        return

    rng = random.Random(args.seed)
    images = load_images(args.images, args.seed)
    rates = [int(r) for r in args.rates.split(",")]
    # Làm nóng: vài request đầu không tính, để mọi worker đã nạp model xong
    print("Làm nóng endpoint (5 request, không tính vào kết quả)...", flush=True)
    for _, _, body in images[:5]:
        send(body)
    t_start = datetime.now(timezone.utc)
    all_rows, summary = [], []
    for rate in rates:
        rows, s = run_stage(rate, args.stage_seconds, images, send, args.workers, rng)
        all_rows += rows
        summary.append(s)
    t_end = datetime.now(timezone.utc)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "requests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(sorted(all_rows, key=lambda r: r["sent_at"]))

    print("\n=== KẾT QUẢ LOAD TEST (đo phía client) ===")
    print(f"{'mức (ảnh/phút)':<16}{'gửi':>6}{'lỗi':>6}{'đạt/phút':>10}{'p50 ms':>9}{'p95 ms':>9}"
          f"{'p99 ms':>9}{'max ms':>9}{'acc':>8}")
    for s in summary:
        print(f"{s['rate_target_per_min']:<16}{s['sent']:>6}{s['errors']:>6}{s['achieved_per_min']:>10}"
              f"{str(s['p50_ms']):>9}{str(s['p95_ms']):>9}{str(s['p99_ms']):>9}{str(s['max_ms']):>9}"
              f"{str(s['accuracy']):>8}")

    result = {"endpoint": args.local_url or ENDPOINT, "start_utc": t_start.isoformat(),
              "end_utc": t_end.isoformat(), "stage_seconds": args.stage_seconds, "stages": summary}
    if args.cw_wait and not args.local_url:
        print(f"\nĐợi {args.cw_wait}s để CloudWatch cập nhật số liệu...", flush=True)
        time.sleep(args.cw_wait)
        result["cloudwatch_per_minute"] = cloudwatch_summary(t_start - timedelta(minutes=1),
                                                             datetime.now(timezone.utc))
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    print(f"\nĐã lưu {out_dir}/requests.csv và summary.json")


if __name__ == "__main__":
    main()
