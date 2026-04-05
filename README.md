# Hệ thống tìm kiếm phòng trọ cho sinh viên 🏠

Dự án Machine Learning dự đoán giá phòng trọ/bất động sản sử dụng Streamlit, scikit-learn và RandomForestRegressor.

## 📁 Cấu trúc thư mục

```plaintext
ten-du-an/
├── app.py              # File chính chạy ứng dụng Streamlit
├── train.py            # Script tiền xử lý dữ liệu và huấn luyện mô hình ML
├── requirements.txt    # Danh sách các thư viện cần thiết
├── models/             # Thư mục chứa mô hình đã huấn luyện
│   └── model.pkl       # File mô hình và LabelEncoders
├── data/               # Thư mục chứa dữ liệu
│   ├── dataset.csv     # Dữ liệu gốc
│   └── processed_dataset.csv # Dữ liệu sau khi tiền xử lý (được tạo ra bởi train.py)
└── README.md           # File hướng dẫn
```

## 🚀 Hướng dẫn cài đặt và chạy local

### Bước 1: Cài đặt thư viện
Đảm bảo bạn đã cài đặt Python. Mở terminal và chạy lệnh sau để cài đặt các thư viện cần thiết:
```bash
pip install -r requirements.txt
```

### Bước 2: Huấn luyện mô hình
Chạy script `train.py` để tiền xử lý dữ liệu, tạo cột giá (price) và huấn luyện mô hình Machine Learning.
```bash
python train.py
```
Sau khi chạy xong, file `models/model.pkl` và `data/processed_dataset.csv` sẽ được tạo ra.

### Bước 3: Chạy ứng dụng Streamlit
Khởi động web app bằng lệnh:
```bash
streamlit run app.py
```
Trình duyệt sẽ tự động mở ứng dụng tại địa chỉ `http://localhost:8501`.

## 🌟 Các tính năng chính
1. **Giới thiệu & EDA:** Khám phá dữ liệu, xem biểu đồ phân bố giá và biểu đồ tương quan giữa các đặc trưng.
2. **Dự đoán Giá:** Nhập thông tin phòng trọ (Thành phố, Quận/Huyện, Diện tích, Số phòng ngủ, Số phòng tắm, Nội thất) để nhận dự đoán giá bằng VNĐ.
3. **Evaluation:** Xem các chỉ số đánh giá mô hình (RMSE, R2 Score) và biểu đồ so sánh giá dự đoán với giá thực tế.

## 🌐 Deployment
Dự án đã sẵn sàng để deploy lên **Streamlit Community Cloud**. Chỉ cần push code lên GitHub và kết nối repository với Streamlit Cloud, chọn file chính là `app.py`.
