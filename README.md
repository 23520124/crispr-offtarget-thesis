# CRISPR/Cas9 Off-target Prediction Thesis

Dự án khóa luận: Dự đoán off-target activity của CRISPR/Cas9 bằng Machine Learning và Deep Learning.

## 1. Cấu trúc thư mục

```text
crispr-offtarget-thesis/
├── data/
│   ├── raw/                 # CSV gốc tải từ Kaggle, không commit lên GitHub
│   ├── interim/             # Dữ liệu trung gian sau EDA nhẹ
│   └── processed/           # Dữ liệu đã xử lý để train model
│
├── notebooks/
│   ├── 01_EDA_CRISPR_Offtarget.ipynb
│   ├── 02_Preprocessing_Encoding.ipynb
│   ├── 03_Baseline_ML.ipynb
│   ├── 04_Train_FNN_CNN_RNN.ipynb
│   └── 05_Evaluation_Comparison.ipynb
│
├── src/
│   ├── data/                # Hàm đọc dữ liệu, chuẩn hóa cột
│   ├── features/            # Hàm tạo đặc trưng mismatch, GC, PAM
│   ├── models/              # Định nghĩa model ML/DL
│   └── utils/               # Hàm tiện ích
│
├── configs/                 # File cấu hình đường dẫn, model, seed
├── scripts/                 # Script chạy từ command line
├── reports/
│   ├── figures/             # Hình ảnh xuất ra từ EDA/training
│   └── tables/              # Bảng kết quả
├── results/                 # CSV kết quả thực nghiệm
├── models/                  # Model đã train, không commit file nặng
└── tests/                   # Unit tests nếu cần
```

## 2. Tạo môi trường ảo venv

### Windows PowerShell

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu bị lỗi quyền chạy script trong PowerShell:

```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Windows CMD

```bash
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Chọn interpreter trong VS Code

1. Mở project bằng VS Code.
2. Nhấn `Ctrl + Shift + P`.
3. Chọn `Python: Select Interpreter`.
4. Chọn interpreter trong `.venv`.

## 4. Cách đặt dữ liệu

Tải các file CSV từ Kaggle và đặt vào:

```text
data/raw/
```

Ví dụ:

```text
data/raw/SITE.csv
data/raw/Haeussler.csv
data/raw/CIRCLE_seq.csv
data/raw/GUIDE-Seq.csv
```

Không commit các file CSV lớn lên GitHub.

## 5. Chạy EDA

```bash
python scripts/run_eda.py --input data/raw/SITE.csv --output results/site_eda_summary.csv
```

Hoặc mở notebook:

```text
notebooks/01_EDA_CRISPR_Offtarget.ipynb
```

## 6. Quy ước Git

Mỗi người nên làm trên branch riêng:

```bash
git checkout -b eda
git checkout -b model-training
```

Không đưa các thư mục sau lên GitHub:

```text
data/
models/
.venv/
```
