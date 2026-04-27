# VAE Combine Model Evaluation

## Mô tả

Script đánh giá mô hình VAE Combine - một mô hình VAE đặc biệt sinh ra 2 outputs:
1. **Binary Map** (Channel 0): Map phân loại nhị phân (mưa/không mưa)
2. **Regression Map** (Channel 1): Map dự đoán cường độ mưa

**Final Output** = Binary Map × Regression Map

## Cấu trúc Model

- Input: 2 channels (in_channels=2)
- Output: 2 channels (out_channels=2)
  - Channel 0: Binary logits (qua sigmoid → binary probability)
  - Channel 1: Regression values (cường độ mưa)
- Final prediction: binary_map * regress_map

## Cách chạy

```bash
# Kích hoạt conda environment
source /N/soft/sles15/miniconda/python3.11.7/24.1.2/bin/activate /N/scratch/tnn3/TMHOA/diffusion

# Chạy evaluation
cd /N/slate/tnn3/hoa/server_backup/Script/VAE_combine
python eval.py
```

## Yêu cầu

- PyTorch
- NumPy
- Pandas
- Matplotlib
- tqdm
- OmegaConf
- openpyxl (để lưu Excel)

## Kết quả

Script sẽ tạo thư mục `results/` chứa:

### 1. Metrics (results/test_results.xlsx)
- **MSE**: Mean Squared Error (chỉ vùng mưa >= 0.2)
- **MSE_full**: MSE toàn bộ ảnh
- **MAE**: Mean Absolute Error (chỉ vùng mưa >= 0.2)
- **MAE_full**: MAE toàn bộ ảnh
- **CC**: Correlation Coefficient
- **CSI**: Critical Success Index
- **BIAS**: Bias Score
- **Precision**: Độ chính xác dự đoán
- **Recall**: Độ phủ
- **F1**: F1-Score

### 2. Visualizations (results/images/)
Mỗi ảnh test sẽ có 4 panels:
- **Binary Map**: Xác suất mưa (0-1)
- **Regression Map**: Cường độ mưa dự đoán
- **Combined (Binary × Regression)**: Kết quả cuối cùng
- **Target**: Ground truth

## Cấu hình

Có thể chỉnh sửa trong eval.py:
- `device`: GPU device (mặc định "cuda:0")
- `checkpoint_path`: Đường dẫn model weights
- `bs`: Batch size (mặc định 2)
- `output_dir`: Thư mục lưu kết quả

## Lưu ý

- Model tự động apply sigmoid cho binary channel
- Threshold 0.2 được dùng để mask vùng không mưa trong visualization
- Chỉ đánh giá trên test set (all_testpath_nonan.json)
