import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib
import os

def process_address(df):
    # 1. Tiền xử lý cột Address: Tách district và city
    def extract_location(address):
        if pd.isna(address) or address == 0:
            return "Unknown", "Unknown"
        parts = [p.strip().rstrip('.') for p in str(address).split(',')]
        if len(parts) >= 2:
            return parts[-2], parts[-1]
        elif len(parts) == 1:
            return "Unknown", parts[0]
        return "Unknown", "Unknown"
    
    if 'Address' in df.columns:
        df[['district', 'city']] = df['Address'].apply(lambda x: pd.Series(extract_location(x)))
    else:
        df['district'] = "Unknown"
        df['city'] = "Unknown"
    return df

def filter_cities(df):
    # 2. Lọc dữ liệu Thành phố
    valid_cities = ["Hà Nội", "Hồ Chí Minh", "Đà Nẵng", "Hưng Yên"] # Thêm Hưng Yên để test với dữ liệu mẫu
    return df[df['city'].isin(valid_cities)].copy() if len(df[df['city'].isin(valid_cities)]) > 0 else df.copy()

def preprocess_features(df):
    # Điền 0 cho toàn bộ các dữ liệu trống theo yêu cầu
    df = df.fillna(0)
    
    # Đảm bảo cột area đúng định dạng và giới hạn từ 10 đến 250 m2
    if 'area' in df.columns:
        df['area'] = pd.to_numeric(df['area'], errors='coerce').fillna(30.0)
        df['area'] = df['area'].clip(lower=10.0, upper=250.0)
    else:
        df['area'] = 30.0
        
    # Giới hạn số phòng ngủ và phòng tắm từ 1 đến 4
    for col in ['bedrooms', 'bathrooms']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(1)
            # Ép giá trị nằm trong khoảng từ 1 đến 4
            df[col] = df[col].clip(lower=1, upper=4).astype(int)
        else:
            df[col] = 1
            
    # Xử lý cột giá (Price)
    if 'Price' in df.columns:
        df['Price'] = pd.to_numeric(df['Price'], errors='coerce').fillna(0)
        # Chỉnh sửa: Nhân với 1,000,000 để ra mức Triệu VNĐ (thay vì 1 tỷ)
        df['price'] = df['Price'] * 1_000_000
    else:
        df['price'] = 0
        
    return df

def main():
    print("Đang đọc dữ liệu...")
    try:
        df = pd.read_csv("data/dataset.csv")
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file data/dataset.csv")
        return
    
    print("Tiền xử lý cột Address...")
    df = process_address(df)
    
    print("Xử lý missing values (điền 0)...")
    df = preprocess_features(df)
    
    print("Lọc dữ liệu Thành phố...")
    df = filter_cities(df)
    
    if len(df) == 0:
        print("Lỗi: Không có dữ liệu nào sau khi lọc!")
        return
        
    # Lưu lại dataset đã xử lý để dùng cho EDA trong app.py
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/processed_dataset.csv", index=False)
    
    print("Chuẩn bị huấn luyện mô hình...")
    # 4. Huấn luyện và Lưu mô hình
    label_encoders = {}
    categorical_cols = ['city', 'district', 'furnishing']
    
    df_encoded = df.copy()
    for col in categorical_cols:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        label_encoders[col] = le
        
    # Features và Target
    features = ['city', 'district', 'area', 'bedrooms', 'bathrooms', 'furnishing']
    X = df_encoded[features]
    y = df_encoded['price']
    
    # Xử lý trường hợp dữ liệu quá ít
    if len(df) < 5:
        print(f"Cảnh báo: Dữ liệu quá ít ({len(df)} dòng) để chia Train/Test. Sẽ dùng toàn bộ dữ liệu để train và test.")
        X_train, X_test = X, X
        y_train, y_test = y, y
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Đang huấn luyện RandomForestRegressor...")
    model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred_test = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    
    # Lưu mô hình và encoders
    os.makedirs("models", exist_ok=True)
    model_data = {
        'model': model,
        'label_encoders': label_encoders,
        'features': features,
        'X_test': X_test,
        'y_test': y_test,
        'rmse': rmse
    }
    joblib.dump(model_data, "models/model.pkl")
    print("Đã lưu mô hình tại models/model.pkl thành công!")

if __name__ == "__main__":
    main()
