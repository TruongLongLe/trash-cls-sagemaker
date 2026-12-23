#!/usr/bin/env python3
"""Dọn sạch tài nguyên suy luận để không tốn tiền: Endpoint, Endpoint config, Model, Alarm, Dashboard.

Mặc định giữ lại SNS topic (miễn phí) và dữ liệu S3. Thêm --all để xóa cả SNS topic
và các SageMaker Model của Batch Transform (trash-model-*).
Cuối cùng in danh sách Endpoint còn lại để chắc chắn không còn gì tính tiền theo giờ.

Ví dụ:
  python3 scripts/teardown.py
  python3 scripts/teardown.py --all
"""
import argparse

import boto3
from botocore.exceptions import ClientError

REGION = "us-east-1"
ENDPOINT = "trash-cls-endpoint"
ALARMS = ["trash-ep-4xx-errors", "trash-ep-5xx-errors", "trash-ep-latency-p95"]
DASHBOARD = "trash-cls-endpoint"
TOPIC = "trash-cls-alerts"


def quiet(fn, what, **kw):
    try:
        fn(**kw)
        print("Đã xóa", what)
    except ClientError as e:
        print(f"Bỏ qua {what}: {e.response['Error']['Code']}")


def main():
    p = argparse.ArgumentParser(description="Dọn tài nguyên Endpoint trash-cls")
    p.add_argument("--all", action="store_true", help="Xóa thêm SNS topic và model của Batch Transform")
    args = p.parse_args()
    session = boto3.Session(region_name=REGION)
    sm, cw = session.client("sagemaker"), session.client("cloudwatch")

    # 1. Endpoint (thứ duy nhất tính tiền theo giờ)
    config_name = None
    try:
        config_name = sm.describe_endpoint(EndpointName=ENDPOINT)["EndpointConfigName"]
        sm.delete_endpoint(EndpointName=ENDPOINT)
        print("Đã gửi lệnh xóa Endpoint", ENDPOINT)
        sm.get_waiter("endpoint_deleted").wait(EndpointName=ENDPOINT,
                                                WaiterConfig={"Delay": 15, "MaxAttempts": 40})
        print("Endpoint đã bị xóa hẳn")
    except ClientError as e:
        print(f"Không có Endpoint {ENDPOINT} ({e.response['Error']['Code']})")

    # 2. Endpoint config và Model do deploy.py tạo
    for c in sm.list_endpoint_configs(NameContains="trash-ep-config", MaxResults=100)["EndpointConfigs"]:
        quiet(sm.delete_endpoint_config, f"endpoint config {c['EndpointConfigName']}",
              EndpointConfigName=c["EndpointConfigName"])
    prefixes = ("trash-ep-model", "trash-model") if args.all else ("trash-ep-model",)
    for m in sm.list_models(MaxResults=100)["Models"]:
        if m["ModelName"].startswith(prefixes):
            quiet(sm.delete_model, f"model {m['ModelName']}", ModelName=m["ModelName"])

    # 3. Alarm và Dashboard
    quiet(cw.delete_alarms, "alarm " + ", ".join(ALARMS), AlarmNames=ALARMS)
    quiet(cw.delete_dashboards, "dashboard " + DASHBOARD, DashboardNames=[DASHBOARD])

    # 4. SNS topic (tùy chọn)
    if args.all:
        sns = session.client("sns")
        try:
            for t in sns.list_topics()["Topics"]:
                if t["TopicArn"].endswith(":" + TOPIC):
                    quiet(sns.delete_topic, "SNS topic " + TOPIC, TopicArn=t["TopicArn"])
        except ClientError as e:
            print("Bỏ qua SNS:", e.response["Error"]["Code"])

    # 5. Kiểm tra lại
    left = sm.list_endpoints(MaxResults=100)["Endpoints"]
    print("\nEndpoint còn lại trong tài khoản:", [e["EndpointName"] for e in left] or "không có")
    print("Endpoint config còn lại:", [c["EndpointConfigName"] for c in
                                       sm.list_endpoint_configs(MaxResults=100)["EndpointConfigs"]] or "không có")


if __name__ == "__main__":
    main()
