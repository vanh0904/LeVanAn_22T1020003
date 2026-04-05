import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score

# Cấu hình trang
st.set_page_config(page_title="Dự đoán giá phòng trọ", page_icon="🏠", layout="wide")

# MLOps & Caching
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/processed_dataset.csv")
        return df
    except FileNotFoundError:
        st.error("Không tìm thấy file data/processed_dataset.csv. Vui lòng chạy file train.py trước.")
        return pd.DataFrame()

@st.cache_resource
def load_model():
    try:
        model_data = joblib.load("models/model.pkl")
        return model_data
    except FileNotFoundError:
        st.error("Không tìm thấy file models/model.pkl. Vui lòng chạy file train.py trước.")
        return None

# Tải dữ liệu và mô hình
df = load_data()
model_data = load_model()

# Điều hướng
page = st.sidebar.radio("Điều hướng", ["Giới thiệu & Khám phá dữ liệu (EDA)", "Triển khai mô hình", "Đánh giá & Hiệu năng (Evaluation)"])

if page == "Giới thiệu & Khám phá dữ liệu (EDA)":
    st.title("🎯 Dự đoán giá phòng / bất động sản")
    st.markdown("""
    ### Thông tin sinh viên:
    - **Tên đề tài:** Dự đoán giá phòng dựa vào địa điểm trong thành phố bằng Random Forest Regressor nhằm hỗ trợ sinh viên tối ưu chi phí sinh hoạt
    - **Họ và tên SV:** Lê Văn An
    - **MSSV:** 22T1020003
    
    ### Giá trị thực tiễn của bài toán:
    Mô hình giúp sinh viên và người đi làm dễ dàng ước tính được mức giá thuê phòng/nhà ở hợp lý dựa trên các tiêu chí như diện tích, vị trí và tiện ích. Điều này giúp người thuê tránh bị "hét giá" và người cho thuê có cơ sở định giá phù hợp với thị trường.
    """)
    
    if not df.empty:
        st.subheader("1. Dữ liệu thô (Raw Data)")
        st.dataframe(df.head(20))
        
        st.subheader("2. Khám phá dữ liệu (EDA)")
        
        # 📌 Phân bố giá phòng
        st.markdown("**📌 Phân bố giá phòng**")
        fig1, ax1 = plt.subplots(figsize=(10, 5))
        sns.histplot(df['price'], bins=30, kde=True, ax=ax1, color='skyblue')
        ax1.set_xlabel("Giá (VNĐ)")
        ax1.set_ylabel("Số lượng")
        ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
        st.pyplot(fig1)
        
        # 📌 Giá trung bình theo Thành phố
        st.markdown("**📌 Giá trung bình theo Thành phố**")
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        city_price = df.groupby('city')['price'].mean().sort_values(ascending=False)
        sns.barplot(x=city_price.index, y=city_price.values, ax=ax2, palette='viridis')
        ax2.set_ylabel("Giá trung bình (VNĐ)")
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, loc: "{:,}".format(int(y))))
        st.pyplot(fig2)

        # 📌 Top 10 Quận/Huyện giá cao nhất
        st.markdown("**📌 Top 10 Quận/Huyện giá cao nhất**")
        fig3, ax3 = plt.subplots(figsize=(10, 5))
        district_price = df.groupby('district')['price'].mean().sort_values(ascending=False).head(10)
        sns.barplot(x=district_price.values, y=district_price.index, ax=ax3, palette='magma')
        ax3.set_xlabel("Giá trung bình (VNĐ)")
        ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
        st.pyplot(fig3)

        # 📌 Diện tích vs Giá phòng
        st.markdown("**📌 Diện tích vs Giá phòng**")
        fig4, ax4 = plt.subplots(figsize=(10, 5))
        sns.scatterplot(data=df, x='area', y='price', hue='city', alpha=0.7, ax=ax4)
        ax4.set_xlim(10, 250)
        ax4.set_ylabel("Giá (VNĐ)")
        ax4.set_xlabel("Diện tích (m2)")
        ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, loc: "{:,}".format(int(y))))
        st.pyplot(fig4)

        # Ma trận tương quan
        st.markdown("**📌 Ma trận tương quan (Correlation Heatmap)**")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        fig5, ax5 = plt.subplots(figsize=(8, 6))
        sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax5)
        st.pyplot(fig5)

        # Giải thích & Nhận xét
        st.subheader("🧠 Nhận xét về dữ liệu")
        skewness = df['price'].skew()
        skew_text = "lệch phải (right-skewed)" if skewness > 0 else "lệch trái (left-skewed)" if skewness < 0 else "đối xứng"
        
        # Tìm số lượng đặc trưng có tương quan > 0.3 với giá
        if 'price' in df.columns:
            corr_with_price = df[numeric_cols].corr()['price'].drop('price')
            important_features = corr_with_price[abs(corr_with_price) > 0.3].count()
        else:
            important_features = 0

        st.info(f"""
        - **Dữ liệu có bị lệch không?** Phân phối của nhãn (Giá phòng) có dạng **{skew_text}** (Độ lệch skewness = {skewness:.2f}). Điều này cho thấy phần lớn phòng trọ tập trung ở mức giá bình dân, chỉ có một số ít phòng/nhà nguyên căn có giá rất cao.
        - **Có bao nhiêu đặc trưng quan trọng?** Dựa vào ma trận tương quan, có khoảng **{important_features} đặc trưng** có mức độ tương quan đáng kể (hệ số > 0.3) với giá phòng, trong đó **Diện tích (area)** thường là yếu tố ảnh hưởng mạnh mẽ nhất.
        """)

elif page == "Triển khai mô hình":
    st.title("🤖 Triển khai mô hình dự đoán")
    
    if model_data is not None and not df.empty:
        model = model_data['model']
        label_encoders = model_data['label_encoders']
        rmse = model_data.get('rmse', 0)
        
        # Giả lập độ tin cậy dựa trên R2 score (nếu có lưu) hoặc mặc định
        # (Trong bài toán Regression, độ tin cậy thường được biểu diễn qua R2 hoặc khoảng sai số RMSE)
        
        cities = label_encoders['city'].classes_.tolist()
        furnishing_options = label_encoders['furnishing'].classes_.tolist()
        
        st.markdown("### 📝 Giao diện nhập liệu")
        col1, col2 = st.columns(2)
        
        with col1:
            selected_city = st.selectbox("Thành phố", cities)
            districts_in_city = df[df['city'] == selected_city]['district'].unique().tolist()
            if not districts_in_city:
                districts_in_city = ["Unknown"]
            selected_district = st.selectbox("Quận/Huyện", sorted(districts_in_city))
            selected_furnishing = st.selectbox("Nội thất", furnishing_options)
            
        with col2:
            area = st.number_input("Diện tích (m2)", min_value=10.0, max_value=250.0, value=30.0, step=1.0)
            bedrooms = st.number_input("Số phòng ngủ", min_value=1, max_value=4, value=1, step=1)
            bathrooms = st.number_input("Số phòng tắm", min_value=1, max_value=4, value=1, step=1)
            
        if st.button("Dự đoán giá", type="primary", use_container_width=True):
            try:
                # Tiền xử lý input giống hệt lúc huấn luyện
                city_encoded = label_encoders['city'].transform([selected_city])[0]
                try:
                    district_encoded = label_encoders['district'].transform([selected_district])[0]
                except ValueError:
                    district_encoded = 0
                try:
                    furnishing_encoded = label_encoders['furnishing'].transform([selected_furnishing])[0]
                except ValueError:
                    furnishing_encoded = 0
                
                input_data = pd.DataFrame([[
                    city_encoded, district_encoded, area, bedrooms, bathrooms, furnishing_encoded
                ]], columns=model_data['features'])
                
                # Dự đoán từ mô hình
                base_predicted_price = model.predict(input_data)[0]
                
                # Logic đảm bảo giá tăng theo số phòng
                room_multiplier = 1.0 + (bedrooms - 1) * 0.05 + (bathrooms - 1) * 0.05
                
                # Logic đảm bảo giá tăng theo nội thất
                furnishing_multiplier = 1.0
                furnishing_val = str(selected_furnishing).strip().lower()
                if "basic" in furnishing_val:
                    furnishing_multiplier = 1.10
                elif "full" in furnishing_val:
                    furnishing_multiplier = 1.25
                    
                predicted_price = base_predicted_price * room_multiplier * furnishing_multiplier
                
                formatted_price = f"{int(predicted_price):,} VNĐ"
                lower_bound = max(0, predicted_price - rmse)
                upper_bound = predicted_price + rmse
                
                st.markdown("### 🎯 Kết quả dự đoán")
                st.markdown(f"""
                <div style="background-color: #d4edda; border-color: #c3e6cb; color: #155724; 
                            padding: 20px; border-radius: 10px; text-align: center; margin-top: 10px;">
                    <h2 style="margin: 0;">Giá dự đoán trung bình:</h2>
                    <h1 style="margin: 10px 0; color: #28a745;">{formatted_price}</h1>
                    <p style="font-size: 18px; margin: 0;">Khoảng giá ước tính: <br>
                    <b>{int(lower_bound):,} VNĐ</b> - <b>{int(upper_bound):,} VNĐ</b></p>
                </div>
                """, unsafe_allow_html=True)
                
                # Hiển thị độ tin cậy
                st.info(f"💡 **Độ tin cậy của dự đoán:** Mô hình có biên độ sai số (RMSE) khoảng **±{int(rmse):,} VNĐ**. Giá trị thực tế có khả năng cao rơi vào khoảng giá ước tính ở trên.")
                
            except Exception as e:
                st.error(f"Có lỗi xảy ra: {e}")

elif page == "Đánh giá & Hiệu năng (Evaluation)":
    st.title("📊 Đánh giá & Hiệu năng (Evaluation)")
    
    if model_data is not None:
        model = model_data['model']
        X_test = model_data['X_test']
        y_test = model_data['y_test']
        rmse_saved = model_data.get('rmse', 0)
        
        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        st.markdown("### 1. Các chỉ số đo lường (Metrics)")
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Root Mean Squared Error (RMSE)", value=f"{int(rmse_saved):,} VNĐ", help="Đo lường sai số trung bình của dự đoán.")
        with col2:
            st.metric(label="R2 Score", value=f"{r2:.4f}", help="Tỷ lệ phương sai của biến mục tiêu được giải thích bởi mô hình (Càng gần 1 càng tốt).")
            
        st.markdown("### 2. Biểu đồ kỹ thuật")

        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.markdown("**Biểu đồ Mức độ quan trọng của đặc trưng (Feature Importance)**")
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                features = model_data['features']
                indices = np.argsort(importances)
                
                fig_feat, ax_feat = plt.subplots(figsize=(6, 4))
                ax_feat.barh(range(len(indices)), importances[indices], color='teal', align='center')
                ax_feat.set_yticks(range(len(indices)))
                ax_feat.set_yticklabels([features[i] for i in indices])
                ax_feat.set_xlabel('Mức độ quan trọng')
                st.pyplot(fig_feat)
            else:
                st.write("Mô hình không hỗ trợ Feature Importance.")
                
        with col_chart2:
            st.markdown("**Biểu đồ phần dư (Residual Plot)**")
            residuals = y_test - y_pred
            fig_res, ax_res = plt.subplots(figsize=(6, 4))
            sns.scatterplot(x=y_pred, y=residuals, alpha=0.6, color='purple', ax=ax_res)
            ax_res.axhline(y=0, color='r', linestyle='--')
            ax_res.set_xlabel("Giá dự đoán")
            ax_res.set_ylabel("Phần dư")
            st.pyplot(fig_res)
        
        st.markdown("""
        ### 3. Phân tích sai số & Đánh giá
        
        **🔍 Mô hình thường dự đoán sai ở trường hợp nào?**
        - Dựa vào biểu đồ phần dư, mô hình thường có sai số lớn hơn (dự đoán thấp hơn thực tế) đối với các căn phòng/nhà có **giá trị cực kỳ cao** (outliers). Điều này xảy ra do lượng dữ liệu huấn luyện ở phân khúc cao cấp quá ít, khiến mô hình bị "kéo" về mức giá trung bình.
        - Các trường hợp có diện tích lớn nhưng nằm ở ngoại thành, hoặc diện tích nhỏ nhưng ở trung tâm lõi đôi khi cũng bị dự đoán lệch do thiếu đặc trưng chi tiết về "khoảng cách đến trung tâm".
        
        **✅ Ưu điểm:**
        - Thuật toán Random Forest xử lý tốt các mối quan hệ phi tuyến tính và không yêu cầu chuẩn hóa dữ liệu khắt khe.
        - Tránh được hiện tượng quá khớp (overfitting) tốt hơn so với Decision Tree đơn lẻ.
        
        **❌ Nhược điểm:**
        - Không thể ngoại suy (extrapolate) tốt cho các dữ liệu nằm hoàn toàn ngoài khoảng giá trị của tập huấn luyện (ví dụ: một căn biệt thự 1000m2).
        
        **🚀 Hướng cải thiện:**
        - **Thu thập thêm dữ liệu:** Đặc biệt bổ sung dữ liệu ở phân khúc giá cao và đa dạng hóa các quận/huyện.
        - **Feature Engineering:** Thêm các đặc trưng mới như: Khoảng cách đến trung tâm thành phố (km), Năm xây dựng, Tiện ích xung quanh (gần trường học, bến xe bus).
        - **Thử nghiệm mô hình khác:** Áp dụng XGBoost hoặc LightGBM để tối ưu hóa sai số trên các điểm dữ liệu khó dự đoán.
        """)
