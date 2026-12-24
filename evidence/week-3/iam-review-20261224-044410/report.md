# Rà soát LabRole theo least privilege

- Learner Lab **chặn đọc nội dung** các policy sau (explicit deny):
  - `c240753a6036346l19061322t1w026262619349-VocLabPolicy3-hTzueCtJM4M9` (arn:aws:iam::026262619349:policy/c240753a6036346l19061322t1w026262619349-VocLabPolicy3-hTzueCtJM4M9): AccessDenied
  - `c240753a6036346l19061322t1w026262619349-VocLabPolicy1-cX8OPJD4MXGI` (arn:aws:iam::026262619349:policy/c240753a6036346l19061322t1w026262619349-VocLabPolicy1-cX8OPJD4MXGI): AccessDenied
  - `c240753a6036346l19061322t1w026262619349-VocLabPolicy2-X4soPw7zMlhi` (arn:aws:iam::026262619349:policy/c240753a6036346l19061322t1w026262619349-VocLabPolicy2-X4soPw7zMlhi): AccessDenied
- Role: `arn:aws:iam::026262619349:role/LabRole`
- Số policy gắn vào: 4 (AmazonSSMManagedInstanceCore, AmazonEKSClusterPolicy, AmazonEC2ContainerRegistryReadOnly, AmazonEKSWorkerNodePolicy)
- Action được Allow: 103, trong đó dùng `*`: 0
- Statement có `Resource: "*"`: 8
- Dịch vụ được cấp quyền (11): autoscaling, ec2, ec2messages, ecr, eks, eks-auth, elasticloadbalancing, iam, kms, ssm, ssmmessages
- Dịch vụ được assume role (52): apigateway.amazonaws.com, application-autoscaling.amazonaws.com, athena.amazonaws.com, autoscaling.amazonaws.com, backup.amazonaws.com, batch.amazonaws.com, cloudformation.amazonaws.com, cloudtrail.amazonaws.com, codecommit.amazonaws.com, codedeploy.amazonaws.com, codewhisperer.amazonaws.com, cognito-idp.amazonaws.com, credentials.iot.amazonaws.com, databrew.amazonaws.com, deepracer.amazonaws.com, dynamodb.amazonaws.com, ec2.amazonaws.com, ec2.application-autoscaling.amazonaws.com, ecs-tasks.amazonaws.com, ecs.amazonaws.com, eks-fargate-pods.amazonaws.com, eks.amazonaws.com, elasticbeanstalk.amazonaws.com, elasticfilesystem.amazonaws.com, elasticloadbalancing.amazonaws.com, elasticmapreduce.amazonaws.com, events.amazonaws.com, firehose.amazonaws.com, forecast.amazonaws.com, glue.amazonaws.com, iot.amazonaws.com, iotanalytics.amazonaws.com, iotevents.amazonaws.com, kinesis.amazonaws.com, kinesisanalytics.amazonaws.com, kms.amazonaws.com, lambda.amazonaws.com, logs.amazonaws.com, pipes.amazonaws.com, rds.amazonaws.com, redshift.amazonaws.com, rekognition.amazonaws.com, resource-groups.amazonaws.com, s3.amazonaws.com, sagemaker.amazonaws.com, scheduler.amazonaws.com, secretsmanager.amazonaws.com, servicecatalog.amazonaws.com, sns.amazonaws.com, sqs.amazonaws.com, ssm.amazonaws.com, states.amazonaws.com

## Key policy KMS
- Enable IAM User Permissions: arn:aws:iam::026262619349:root -> 1 action
- Allow access for Key Administrators: arn:aws:iam::026262619349:role/voclabs -> 15 action
- Allow use of the key: arn:aws:iam::026262619349:role/LabRole -> 5 action
- Allow attachment of persistent resources: arn:aws:iam::026262619349:role/LabRole -> 3 action

## API LabRole thực sự đã gọi (CloudTrail)

| Action | Số lần | Có trong policy đề xuất |
|---|---|---|
| `kms:Decrypt` | 154 | có |
| `ecr:GetDownloadUrlForLayer` | 36 | có |
| `ecr:BatchGetImage` | 17 | có |
| `kms:GenerateDataKey` | 14 | có |
| `logs:CreateLogStream` | 6 | có |
| `logs:CreateLogGroup` | 5 | có |
| `ecr:GetAuthorizationToken` | 4 | có |
| `kms:CreateGrant` | 3 | có |
| `s3:GetBucketLocation` | 2 | có |

- Policy đề xuất có 17 action, cấp cho 5 dịch vụ
- API đã gọi nhưng thiếu trong đề xuất: không có
- Action trong đề xuất chưa thấy trong CloudTrail: cloudwatch:PutMetricData, ecr:BatchCheckLayerAvailability, kms:DescribeKey, logs:DescribeLogStreams, logs:PutLogEvents, s3:GetObject, s3:ListBucket, s3:PutObject (CloudTrail mặc định không ghi data event như s3:GetObject/PutObject, logs:PutLogEvents)


## Mô phỏng bằng IAM Policy Simulator

| Thao tác | LabRole hiện tại | Policy đề xuất |
|---|---|---|
| đọc dữ liệu train (`s3:GetObject`) | allowed | allowed |
| ghi model (`s3:PutObject`) | allowed | allowed |
| ghi đè dữ liệu train (`s3:PutObject`) | allowed | implicitDeny |
| xóa model (`s3:DeleteObject`) | allowed | implicitDeny |
| đọc bucket khác (`s3:GetObject`) | allowed | implicitDeny |
| giải mã bằng khóa của nhóm (`kms:Decrypt`) | allowed | allowed |
| giải mã bằng khóa khác (`kms:Decrypt`) | allowed | implicitDeny |
| xóa khóa KMS (`kms:ScheduleKeyDeletion`) | allowed | implicitDeny |
| kéo image trash-train (`ecr:BatchGetImage`) | allowed | allowed |
| đẩy image mới (`ecr:PutImage`) | allowed | implicitDeny |
| tạo IAM user (`iam:CreateUser`) | implicitDeny | implicitDeny |
| tạo máy EC2 (`ec2:RunInstances`) | allowed | implicitDeny |