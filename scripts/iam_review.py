#!/usr/bin/env python3
"""Rà soát LabRole theo nguyên tắc đặc quyền tối thiểu (least privilege).

Các bước (chỉ ĐỌC, không thay đổi gì trong tài khoản):
  1. Đọc trust policy và toàn bộ policy gắn vào LabRole, đếm số quyền dùng dấu * (wildcard)
  2. Đọc key policy của khóa KMS trash-cls-cmk
  3. Dùng CloudTrail (lịch sử 90 ngày) liệt kê các API mà LabRole THỰC SỰ đã gọi khi chạy
     Training Job, Batch Transform, Endpoint
  4. So sánh với bản đề xuất docs/least_privilege_policy.json
  5. Kiểm tra bản đề xuất bằng IAM Access Analyzer và IAM Policy Simulator (nếu lab cho phép)
Kết quả lưu ở results/iam-review-<thời gian>/ (các file JSON/CSV và report.md)

"""
import argparse
import csv
import fnmatch
import json
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

REGION = "us-east-1"
ROLE = "LabRole"
KMS_ALIAS = "alias/trash-cls-cmk"
BUCKET = "trash-cls-026262619349"
SOURCES = {"sagemaker.amazonaws.com": "sagemaker", "ecr.amazonaws.com": "ecr",
           "kms.amazonaws.com": "kms", "logs.amazonaws.com": "logs",
           "s3.amazonaws.com": "s3", "monitoring.amazonaws.com": "cloudwatch"}


def parse_args():
    p = argparse.ArgumentParser(description="Rà soát LabRole theo least privilege")
    p.add_argument("--role", default=ROLE)
    p.add_argument("--days", type=int, default=14, help="Số ngày lịch sử CloudTrail cần đọc (tối đa 90)")
    p.add_argument("--max-events", type=int, default=1500, help="Số sự kiện tối đa đọc cho mỗi dịch vụ")
    p.add_argument("--policy", default="docs/least_privilege_policy.json")
    return p.parse_args()


def as_list(x):
    return x if isinstance(x, list) else [x]


def try_call(label, fn, **kw):
    try:
        return fn(**kw)
    except ClientError as e:
        print(f"  [không đọc được {label}: {e.response['Error']['Code']}]")
        return None


def read_role(iam, role):
    """Đọc trust policy và các policy của role. Learner Lab có thể chặn đọc nội dung policy
    (explicit deny), khi đó vẫn ghi lại tên/ARN policy và lý do không đọc được."""
    r = iam.get_role(RoleName=role)["Role"]
    trust = r["AssumeRolePolicyDocument"]
    services = sorted({s for st in as_list(trust["Statement"])
                       for s in as_list(st.get("Principal", {}).get("Service", []))})
    policies, blocked = {}, {}
    attached = try_call("danh sách managed policy", iam.list_attached_role_policies, RoleName=role)
    for ap in (attached or {}).get("AttachedPolicies", []):
        try:
            meta = iam.get_policy(PolicyArn=ap["PolicyArn"])["Policy"]
            doc = iam.get_policy_version(PolicyArn=ap["PolicyArn"],
                                         VersionId=meta["DefaultVersionId"])["PolicyVersion"]["Document"]
            policies[ap["PolicyName"]] = doc
        except ClientError as e:
            blocked[ap["PolicyName"]] = {"arn": ap["PolicyArn"], "error": e.response["Error"]["Code"],
                                         "message": e.response["Error"]["Message"][:300]}
    inline = try_call("danh sách inline policy", iam.list_role_policies, RoleName=role)
    for name in (inline or {}).get("PolicyNames", []):
        try:
            policies[f"inline:{name}"] = iam.get_role_policy(RoleName=role, PolicyName=name)["PolicyDocument"]
        except ClientError as e:
            blocked[f"inline:{name}"] = {"error": e.response["Error"]["Code"],
                                         "message": e.response["Error"]["Message"][:300]}
    return r["Arn"], trust, services, policies, blocked


def analyse(policies):
    allow_actions, wildcard_actions, star_resource, services = set(), set(), 0, set()
    for doc in policies.values():
        for st in as_list(doc.get("Statement", [])):
            if st.get("Effect") != "Allow":
                continue
            acts = as_list(st.get("Action", []))
            allow_actions.update(acts)
            wildcard_actions.update(a for a in acts if "*" in a)
            services.update(a.split(":")[0] for a in acts if ":" in a)
            if "*" in as_list(st.get("Resource", [])):
                star_resource += 1
    return {"allow_actions": len(allow_actions), "wildcard_actions": sorted(wildcard_actions),
            "statements_with_resource_star": star_resource, "services": sorted(services)}


def used_actions(ct, role, days, max_events):
    start = datetime.now(timezone.utc) - timedelta(days=min(days, 90))
    counts = Counter()
    for source, prefix in SOURCES.items():
        n, token = 0, None
        while n < max_events:
            kw = {"LookupAttributes": [{"AttributeKey": "EventSource", "AttributeValue": source}],
                  "StartTime": start, "MaxResults": 50}
            if token:
                kw["NextToken"] = token
            try:
                resp = ct.lookup_events(**kw)
            except ClientError as e:
                if e.response["Error"]["Code"] == "ThrottlingException":
                    time.sleep(2)
                    continue
                print(f"  [CloudTrail {source}: {e.response['Error']['Code']}]")
                break
            for ev in resp["Events"]:
                n += 1
                d = json.loads(ev["CloudTrailEvent"])
                ident = d.get("userIdentity", {})
                issuer = ident.get("sessionContext", {}).get("sessionIssuer", {}).get("userName")
                if issuer == role or f":assumed-role/{role}/" in ident.get("arn", ""):
                    counts[f"{prefix}:{d['eventName']}"] += 1
            token = resp.get("NextToken")
            if not token:
                break
            time.sleep(0.6)  # CloudTrail LookupEvents giới hạn 2 request/giây
        print(f"  {source:<26} đã đọc {n} sự kiện")
    return counts


def policy_actions(doc):
    return sorted({a for st in doc["Statement"] if st["Effect"] == "Allow" for a in as_list(st["Action"])})


def covered(action, patterns):
    return any(fnmatch.fnmatchcase(action.lower(), p.lower()) for p in patterns)


def sim_cases(account, key_arn):
    return [
        ("s3:GetObject", f"arn:aws:s3:::{BUCKET}/dataset/train/metal/metal1.jpg", "đọc dữ liệu train"),
        ("s3:PutObject", f"arn:aws:s3:::{BUCKET}/models/job/output/model.tar.gz", "ghi model"),
        ("s3:PutObject", f"arn:aws:s3:::{BUCKET}/dataset/train/x.jpg", "ghi đè dữ liệu train"),
        ("s3:DeleteObject", f"arn:aws:s3:::{BUCKET}/models/x", "xóa model"),
        ("s3:GetObject", "arn:aws:s3:::bucket-khac/file", "đọc bucket khác"),
        ("kms:Decrypt", key_arn, "giải mã bằng khóa của nhóm"),
        ("kms:Decrypt", f"arn:aws:kms:{REGION}:{account}:key/khoa-khac", "giải mã bằng khóa khác"),
        ("kms:ScheduleKeyDeletion", key_arn, "xóa khóa KMS"),
        ("ecr:BatchGetImage", f"arn:aws:ecr:{REGION}:{account}:repository/trash-train", "kéo image trash-train"),
        ("ecr:PutImage", f"arn:aws:ecr:{REGION}:{account}:repository/trash-train", "đẩy image mới"),
        ("iam:CreateUser", "*", "tạo IAM user"),
        ("ec2:RunInstances", "*", "tạo máy EC2"),
    ]


def simulate(iam, doc, account, key_arn):
    """Mô phỏng bản policy đề xuất."""
    rows = []
    for action, res, desc in sim_cases(account, key_arn):
        r = iam.simulate_custom_policy(PolicyInputList=[json.dumps(doc)], ActionNames=[action],
                                       ResourceArns=[res])["EvaluationResults"][0]
        rows.append({"action": action, "resource": res, "mo_ta": desc, "ket_qua": r["EvalDecision"]})
    return rows


def simulate_role(iam, role_arn, account, key_arn):
    """Mô phỏng chính LabRole hiện tại với cùng các thao tác (không cần đọc nội dung policy)."""
    out = {}
    for action, res, desc in sim_cases(account, key_arn):
        r = iam.simulate_principal_policy(PolicySourceArn=role_arn, ActionNames=[action],
                                          ResourceArns=[res])["EvaluationResults"][0]
        out[(action, res)] = r["EvalDecision"]
    return out


def main():
    args = parse_args()
    session = boto3.Session(region_name=REGION)
    iam, kms, ct = session.client("iam"), session.client("kms"), session.client("cloudtrail")
    account = session.client("sts").get_caller_identity()["Account"]
    out = Path("results") / f"iam-review-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    report = [f"# Rà soát {args.role} theo least privilege", ""]

    print(f"1. Đọc {args.role} ...")
    role_arn, trust, trust_services, policies, blocked = read_role(iam, args.role)
    (out / "labrole_trust_policy.json").write_text(json.dumps(trust, indent=2))
    (out / "labrole_policies.json").write_text(json.dumps({"readable": policies, "blocked": blocked},
                                                          indent=2))
    for name, b in blocked.items():
        print(f"  KHÔNG đọc được nội dung {name}: {b['error']} (Learner Lab chặn)")
    if blocked:
        report += ["- Learner Lab **chặn đọc nội dung** các policy sau (explicit deny):"]
        report += [f"  - `{n}` ({b.get('arn', '')}): {b['error']}" for n, b in blocked.items()]
    a = analyse(policies)
    print(f"  đọc được {len(policies)} policy, {a['allow_actions']} action được Allow, "
          f"{len(a['wildcard_actions'])} action dùng *, {a['statements_with_resource_star']} statement có Resource \"*\"")
    print(f"  Dịch vụ được cấp quyền ({len(a['services'])}): {', '.join(a['services'])}")
    print(f"  Dịch vụ được phép assume role ({len(trust_services)}): {', '.join(trust_services)}")
    report += [f"- Role: `{role_arn}`", f"- Số policy gắn vào: {len(policies)} ({', '.join(policies)})",
               f"- Action được Allow: {a['allow_actions']}, trong đó dùng `*`: {len(a['wildcard_actions'])}",
               f"- Statement có `Resource: \"*\"`: {a['statements_with_resource_star']}",
               f"- Dịch vụ được cấp quyền ({len(a['services'])}): {', '.join(a['services'])}",
               f"- Dịch vụ được assume role ({len(trust_services)}): {', '.join(trust_services)}", ""]

    print("2. Đọc key policy của", KMS_ALIAS, "...")
    key = kms.describe_key(KeyId=KMS_ALIAS)["KeyMetadata"]
    kp = try_call("key policy", kms.get_key_policy, KeyId=key["KeyId"], PolicyName="default")
    if kp:
        kp_doc = json.loads(kp["Policy"])
        (out / "kms_key_policy.json").write_text(json.dumps(kp_doc, indent=2))
        report.append("## Key policy KMS")
        for st in kp_doc["Statement"]:
            principals = as_list(st.get("Principal", {}).get("AWS", st.get("Principal")))
            line = f"- {st.get('Sid', '(không tên)')}: {', '.join(map(str, principals))} -> {len(as_list(st['Action']))} action"
            print(" ", line)
            report.append(line)
        report.append("")

    print(f"3. Đọc CloudTrail {args.days} ngày gần nhất (có thể mất vài phút) ...")
    counts = used_actions(ct, args.role, args.days, args.max_events)
    with open(out / "cloudtrail_labrole_actions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["action", "so_lan"])
        w.writerows(counts.most_common())

    print("4. So sánh với", args.policy, "...")
    proposed = json.loads(Path(args.policy).read_text())
    patterns = policy_actions(proposed)
    report += ["## API LabRole thực sự đã gọi (CloudTrail)", "",
               "| Action | Số lần | Có trong policy đề xuất |", "|---|---|---|"]
    print(f"  {'action':<40}{'số lần':>8}  có trong đề xuất")
    missing = []
    for act, n in counts.most_common():
        ok = covered(act, patterns)
        if not ok:
            missing.append(act)
        print(f"  {act:<40}{n:>8}  {'có' if ok else 'KHÔNG'}")
        report.append(f"| `{act}` | {n} | {'có' if ok else '**không**'} |")
    unseen = [p for p in patterns if not any(fnmatch.fnmatchcase(c.lower(), p.lower()) for c in counts)]
    report += ["", f"- Policy đề xuất có {len(patterns)} action, cấp cho {len({p.split(':')[0] for p in patterns})} dịch vụ",
               f"- API đã gọi nhưng thiếu trong đề xuất: {', '.join(missing) or 'không có'}",
               f"- Action trong đề xuất chưa thấy trong CloudTrail: {', '.join(unseen) or 'không có'} "
               "(CloudTrail mặc định không ghi data event như s3:GetObject/PutObject, logs:PutLogEvents)", ""]
    print(f"  Thiếu trong đề xuất: {missing or 'không có'}")

    print("5. Kiểm tra bản đề xuất ...")
    aa = try_call("Access Analyzer", session.client("accessanalyzer").validate_policy,
                  policyDocument=json.dumps(proposed), policyType="IDENTITY_POLICY")
    if aa is not None:
        findings = aa.get("findings", [])
        print(f"  Access Analyzer: {len(findings)} phát hiện")
        for fd in findings:
            print(f"   - {fd['findingType']}: {fd['issueCode']}")
        report.append(f"- IAM Access Analyzer validate-policy: {len(findings)} phát hiện "
                      + "".join(f"\n  - {fd['findingType']}: {fd['issueCode']}" for fd in findings))
    sim = try_call("Policy Simulator (đề xuất)", simulate, iam=iam, doc=proposed, account=account,
                   key_arn=key["Arn"])
    cur = try_call("Policy Simulator (LabRole hiện tại)", simulate_role, iam=iam, role_arn=role_arn,
                   account=account, key_arn=key["Arn"]) or {}
    if sim:
        report += ["", "## Mô phỏng bằng IAM Policy Simulator", "",
                   "| Thao tác | LabRole hiện tại | Policy đề xuất |", "|---|---|---|"]
        print(f"  {'thao tác':<32}{'action':<26}{'LabRole':<15}đề xuất")
        for r in sim:
            r["labrole_hien_tai"] = cur.get((r["action"], r["resource"]), "?")
            print(f"  {r['mo_ta']:<32}{r['action']:<26}{r['labrole_hien_tai']:<15}{r['ket_qua']}")
            report.append(f"| {r['mo_ta']} (`{r['action']}`) | {r['labrole_hien_tai']} | {r['ket_qua']} |")
        (out / "policy_simulation.json").write_text(json.dumps(sim, indent=2, ensure_ascii=False))

    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"\nĐã lưu kết quả vào {out}/ (report.md, labrole_policies.json, kms_key_policy.json, ...)")


if __name__ == "__main__":
    main()
