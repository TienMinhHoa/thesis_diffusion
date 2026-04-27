# Tóm tắt: VAE Combine Evaluation

## Những gì đã làm

### 1. Cập nhật eval.py
File [eval.py](eval.py) đã được cập nhật hoàn toàn để:

#### a) Hiểu đúng cấu trúc model VAE Combine
- Model có **2 input channels** và **2 output channels**:
  - Channel 0: Binary logits (phân loại mưa/không mưa)
  - Channel 1: Regression values (cường độ mưa)

#### b) Xử lý output đúng cách
```python
# Tách 2 channels
binary_map = sigmoid(output[:, 0])      # Áp dụng sigmoid
regress_map = output[:, 1]              # Giá trị regression

# Kết hợp để có final prediction
final_map = binary_map * regress_map
```

#### c) Đánh giá chính xác
- So sánh **final_map** (không phải từng channel riêng lẻ) với ground truth
- Tính toán metrics: MSE, MAE, CC, CSI, BIAS, Precision, Recall, F1

#### d) Visualization đầy đủ
Mỗi sample hiển thị 4 panels:
1. Binary Map (xác suất mưa)
2. Regression Map (cường độ dự đoán)
3. Combined Map (binary × regression)
4. Target (ground truth)

### 2. Tạo test_model.py
Script kiểm tra nhanh:
- Load model và weights
- Test với dummy input
- Verify output shapes và ranges
- Đảm bảo binary × regression hoạt động đúng

### 3. Tạo README_EVAL.md
Documentation đầy đủ về:
- Cách model hoạt động
- Hướng dẫn chạy
- Giải thích metrics
- Cấu trúc output

## Điểm khác biệt chính so với code cũ

| Aspect | Code cũ | Code mới |
|--------|---------|----------|
| Output channels | Không phân biệt | 2 channels riêng biệt |
| Binary processing | Không có | Sigmoid trên channel 0 |
| Final prediction | output trực tiếp | binary × regression |
| Visualization | 2 panels | 4 panels (chi tiết hơn) |
| Device | Hardcode cuda:2 | Tự động phát hiện |
| Paths | Absolute paths cũ | Paths tương đối trong folder |

## Cách sử dụng

### Test nhanh model:
```bash
cd /N/slate/tnn3/hoa/server_backup/Script/VAE_combine
python test_model.py
```

### Chạy full evaluation:
```bash
python eval.py
```

### Kết quả:
- `results/test_results.xlsx`: Bảng metrics
- `results/images/`: Ảnh visualization

## Điều chỉnh thêm (nếu cần)

### Thay đổi device:
```python
device = "cuda:1"  # hoặc "cuda:2", v.v.
```

### Thay đổi checkpoint:
```python
checkpoint_path = "/path/to/your/checkpoint.pt"
```

### Thay đổi batch size:
```python
dm = PrecipitationModule(..., bs=4)  # thay vì 2
```

## Notes quan trọng

1. **Binary channel**: Cần sigmoid vì output là logits
2. **Regression channel**: Có thể âm hoặc dương, không cần activation
3. **Final prediction**: Nhân 2 channels lại để có kết quả cuối
4. **Threshold 0.2**: Dùng để mask visualization, không ảnh hưởng metrics
5. **Target shape**: Model expect input shape [B, 2, H, W]

## Model Architecture Summary

```
Input: [B, 2, 240, 240]
   ↓
Encoder → Latent Space (8 channels)
   ↓
Decoder
   ↓
Output: [B, 2, 240, 240]
   ├── Channel 0 (Binary logits) → Sigmoid → Binary Map [0,1]
   └── Channel 1 (Regression) → Regression Map [任意值]
        ↓
Final = Binary Map × Regression Map
```

Đây là cách đúng để đánh giá VAE Combine model!
