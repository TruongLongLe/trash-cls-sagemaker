# Phân tích lỗi – Cải tiến A trên 300 ảnh test

- Accuracy: **0.8900** (267/300)
- Macro precision / recall / F1: 0.8909 / 0.8900 / 0.8898

| Lớp | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| cardboard | 0.9298 | 0.8833 | 0.9060 | 60 |
| glass | 0.8525 | 0.8667 | 0.8595 | 60 |
| metal | 0.9180 | 0.9333 | 0.9256 | 60 |
| paper | 0.8615 | 0.9333 | 0.8960 | 60 |
| plastic | 0.8929 | 0.8333 | 0.8621 | 60 |

## 33 ảnh sai theo cặp nhầm lẫn

| Thật → Dự đoán | Số ảnh |
|---|---|
| cardboard → paper | 7 |
| plastic → glass | 7 |
| glass → metal | 4 |
| glass → plastic | 4 |
| paper → cardboard | 4 |
| metal → plastic | 2 |
| metal → glass | 2 |
| plastic → paper | 2 |
| plastic → metal | 1 |

- Ảnh sai với độ tin cậy ≥ 0,90: 12
- Baseline sai 62 ảnh; Cải tiến A sửa được 38, sai mới 9, cả hai cùng sai 24
