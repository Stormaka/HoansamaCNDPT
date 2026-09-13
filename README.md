# 🔊 PHÂN LOẠI ÂM THANH MÔI TRƯỜNG (Environmental Sound Classification - ESC)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Librosa](https://img.shields.io/badge/Librosa-Audio%20Analysis-7B2D8B?style=for-the-badge)](https://librosa.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

> **Dự án ứng dụng Xử lý tín hiệu âm thanh (Audio Signal Processing) kết hợp Học máy (Machine Learning)** để tự động phân loại âm thanh từ môi trường thực tế thành các lớp: tiếng còi xe (`car_horn`), còi hú (`siren`), tiếng khóc trẻ em (`baby_cry`), tiếng mưa (`rain`) và tiếng chó sủa (`dog_bark`).

---

## 📌 MỤC LỤC
- [1. Bài Toán & Mục Tiêu](#1-bài-toán--mục-tiêu)
- [2. Bộ Dữ Liệu ESC-50](#2-bộ-dữ-liệu-esc-50)
- [3. Cấu Trúc Dự Án](#3-cấu-trúc-dự-án)
- [4. Công Cụ & Thư Viện Sử Dụng](#4-công-cụ--thư-viện-sử-dụng)
- [5. Quy Trình Xử Lý (Pipeline)](#5-quy-trình-xử-lý-pipeline)
- [6. Các Bước Thực Hiện Chi Tiết](#6-các-bước-thực-hiện-chi-tiết)
- [7. Kết Quả & Đánh Giá Mô Hình](#7-kết-quả--đánh-giá-mô-hình)
- [8. Hướng Dẫn Cài Đặt & Chạy](#8-hướng-dẫn-cài-đặt--chạy)

---

## 1. BÀI TOÁN & MỤC TIÊU

### 1.1. Bối cảnh
Phân loại âm thanh môi trường (ESC) là bài toán quan trọng trong Xử lý âm thanh và Nhận diện mẫu. Ứng dụng thực tế: hệ thống cảnh báo thông minh, thiết bị hỗ trợ người khiếm thính, giám sát môi trường đô thị, nhà thông minh.

### 1.2. Mục tiêu
- Thu thập & tổ chức dữ liệu âm thanh WAV từ ESC-50
- Tiền xử lý tín hiệu: chuẩn hóa SR, cắt/đệm về 4 giây, Pre-Emphasis
- Trích xuất đặc trưng: MFCC, ZCR, Spectral Roll-off
- Huấn luyện & so sánh nhiều mô hình: Random Forest, SVM, Gradient Boosting
- Đánh giá theo F1-Score, Confusion Matrix, Classification Report
- Demo dự đoán trực tiếp trên file WAV mới

---

## 2. BỘ DỮ LIỆU ESC-50

| Thuộc tính | Chi tiết |
| :--- | :--- |
| **Tên** | ESC-50: Dataset for Environmental Sound Classification |
| **Nguồn** | https://github.com/karoldvl/ESC-50 |
| **Tổng số lớp** | 50 lớp âm thanh môi trường |
| **Lớp sử dụng** | 5: car_horn, siren, baby_cry, rain, dog_bark |
| **Định dạng** | WAV, 44.1 kHz, 5 giây/file |
| **Tham số chuẩn hóa** | Sample rate: 22.050 Hz, Độ dài: 4 giây cố định |

| Nhãn gốc ESC-50 | Nhãn dự án | Mô tả |
| :--- | :--- | :--- |
| car_horn | car | Tiếng còi xe ô tô |
| siren | siren | Tiếng còi hú xe cấp cứu / cảnh sát |
| crying_baby | baby_cry | Tiếng khóc trẻ sơ sinh |
| rain | rain | Tiếng mưa rơi |
| dog | dog_bark | Tiếng chó sủa |

---

## 3. CẤU TRÚC DỰ ÁN

```
HoansamaCNDPT/
├── hoansamatoohot (4).ipynb   <- Notebook chính
├── data/
│   ├── raw/                    <- Dữ liệu WAV gốc (car, siren, baby_cry, rain, dog_bark)
│   └── processed/              <- Đặc trưng đã trích xuất (CSV)
├── models/                     <- Mô hình đã huấn luyện (.joblib)
├── outputs/figures/            <- Biểu đồ, đồ thị kết quả
├── src/                        <- Module Python
└── README.md
```

---

## 4. CÔNG CỤ & THƯ VIỆN SỬ DỤNG

| Lĩnh vực | Thư viện | Vai trò |
| :--- | :--- | :--- |
| **Xử lý âm thanh** | librosa | Load WAV, MFCC, ZCR, Spectral Roll-off, Waveform |
| **Xử lý số liệu** | numpy, pandas | Mảng số, DataFrame đặc trưng |
| **Machine Learning** | scikit-learn | Train/test split, mô hình, Confusion Matrix, F1 |
| **Lưu mô hình** | joblib | Serialize/Deserialize mô hình |
| **Trực quan hóa** | matplotlib | Histogram, F1 chart, Waveform, MFCC heatmap |
| **Đọc file audio** | soundfile | Đọc/ghi WAV an toàn |

---

## 5. QUY TRÌNH XỬ LÝ (PIPELINE)

```
ESC-50 Dataset (WAV)
    ↓
Lọc 5 lớp mục tiêu
    ↓
Tiền xử lý: Chuẩn hóa SR=22050Hz, Pad/Trim=4s, Pre-Emphasis(α=0.97)
    ↓
Trích xuất đặc trưng: MFCC×13, ZCR, Spectral Roll-off → 75 chiều/file
    ↓
Lưu features.csv
    ↓
Train/Test Split 80/20 (Stratified)
    ↓
Huấn luyện: Random Forest | SVM | Gradient Boosting
    ↓
Đánh giá: F1-Score, Confusion Matrix, Classification Report
    ↓
Lưu mô hình tốt nhất (best_model.joblib)
    ↓
Demo dự đoán file WAV mới
```

---

## 6. CÁC BƯỚC THỰC HIỆN CHI TIẾT

### Bước 1: Khởi tạo cấu trúc dự án
Tạo cây thư mục đầy đủ bằng `pathlib.Path.mkdir`.

### Bước 2: Cài đặt thư viện
```bash
pip install librosa pandas numpy scikit-learn matplotlib joblib soundfile
```

### Bước 3: Tải bộ dữ liệu ESC-50
Tự động tải `master.zip` từ GitHub, giải nén và lọc 5 lớp mục tiêu theo `esc50.csv`.

### Bước 4: Tiền xử lý tín hiệu âm thanh
- Chuẩn hóa sample rate về fs = 22.050 Hz
- Pad (đệm không) hoặc Trim (cắt) về đúng T = 4 giây
- Bộ lọc Pre-Emphasis: y'[n] = y[n] - 0.97 × y[n-1]

### Bước 5: Trích xuất đặc trưng âm học (75 chiều)

| Đặc trưng | Số chiều | Ý nghĩa |
| :--- | :---: | :--- |
| MFCC (13 coefficients) | 13×5=65 | Phổ tần số thang Mel, mô phỏng thính giác người |
| ZCR (Zero Crossing Rate) | 1×5=5 | Tần suất tín hiệu đổi dấu |
| Spectral Roll-off | 1×5=5 | Tần số tại đó 85% năng lượng phổ tập trung |

> Với mỗi đặc trưng: tính 5 thống kê — mean, std, min, max, median.

### Bước 6: Chuẩn bị Train/Test
Chia 80% train / 20% test với `stratify=y` đảm bảo cân bằng lớp.

### Bước 7: Huấn luyện mô hình
- **Random Forest:** Ensemble nhiều cây quyết định, chống overfitting tốt
- **SVM:** Tìm siêu phẳng phân tách trong không gian đặc trưng cao chiều
- **Gradient Boosting:** Tăng cường tuần tự, tối ưu loss function

### Bước 8: Đánh giá & Trực quan hóa
- Confusion Matrix, Classification Report, F1-Score theo lớp
- Histogram đặc trưng, Waveform, MFCC Heatmap

### Bước 9: Lưu mô hình
```python
import joblib
joblib.dump(best_model, "models/best_model.joblib")
```

### Bước 10: Demo dự đoán file mới
```python
model = joblib.load("models/best_model.joblib")
# → Dự đoán nhãn lớp cho file WAV bất kỳ
```

---

## 7. KẾT QUẢ & ĐÁNH GIÁ MÔ HÌNH

| Lớp âm thanh | Đặc điểm âm học | Độ khó phân loại |
| :--- | :--- | :---: |
| 🚗 car_horn | Tần số cơ bản rõ, nhịp ngắt quãng | Thấp |
| 🚨 siren | Tần số biến đổi có quy luật (frequency sweep) | Thấp |
| 👶 baby_cry | ZCR cao, dải tần trung - cao | Trung bình |
| 🌧️ rain | Năng lượng phân bổ đều, ZCR rất cao | Trung bình |
| 🐕 dog_bark | Cấu trúc xung ngắn, lặp lại | Thấp - Trung bình |

---

## 8. HƯỚNG DẪN CÀI ĐẶT & CHẠY

```bash
# Clone repository
git clone https://github.com/Stormaka/HoansamaCNDPT.git
cd HoansamaCNDPT

# Cài đặt thư viện
pip install librosa pandas numpy scikit-learn matplotlib joblib soundfile

# Chạy notebook
jupyter notebook "hoansamatoohot (4).ipynb"
```

**Chuẩn bị dữ liệu:**
- **Tự động:** Chạy cell 2.1 để tải ESC-50 từ GitHub
- **Thủ công:** Đặt file WAV vào `data/raw/<ten_lop>/*.wav`

---

## 👨‍💻 THÔNG TIN DỰ ÁN
- **Repository:** [Stormaka/HoansamaCNDPT](https://github.com/Stormaka/HoansamaCNDPT)
- **Chủ đề:** Environmental Sound Classification (ESC) với MFCC & Machine Learning
- **Hoàn thành:** Năm 2026
