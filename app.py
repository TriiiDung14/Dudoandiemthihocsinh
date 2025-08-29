import os
import numpy as np
import pandas as pd
import streamlit as st
import joblib

# =============================
# 0) Cấu hình trang & CSS
# =============================
st.set_page_config(page_title="Dự đoán điểm Toán", page_icon="📈", layout="centered")

# Hàm để đọc và áp dụng CSS từ file riêng
def load_css(file_name):
    with open(file_name, "r", encoding="utf-8") as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)


# Gọi hàm để áp dụng CSS từ file style.css
load_css("style.css")

# Khung bao ngoài đã được xóa, nội dung hiển thị trực tiếp
st.markdown('<div class="header-container"><h1 class="header-title">📈 Dự đoán điểm Toán</h1><p class="header-subtitle">Sử dụng mô hình AI để dự đoán điểm số môn Toán của học sinh.</p></div>', unsafe_allow_html=True)

# =============================
# 1) Load model đã train
# =============================
MODEL_PATH = "best_math_score_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error(f"❌ Không tìm thấy file model: `{MODEL_PATH}`.")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
    with st.sidebar:
        st.markdown("### ⚙️ Trạng thái hệ thống")
        st.success(f"✅ Đã tải model thành công: `{MODEL_PATH}`")
        st.caption("Mô hình bao gồm tiền xử lý và thuật toán học máy.")
except Exception as e:
    st.error(f"❌ Lỗi khi tải model: {e}")
    st.stop()

# =============================
# 2) Form nhập liệu
# =============================
st.markdown('<h3>📝 Thông tin học sinh</h3>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Giới tính", ["male", "female"], help="Chọn giới tính của học sinh.")
    race = st.selectbox("Nhóm chủng tộc", ["group A", "group B", "group C", "group D", "group E"], help="Nhóm chủng tộc của học sinh.")
    parent_edu = st.selectbox("Trình độ học vấn của cha mẹ", [
        "some high school", "high school", "some college",
        "associate's degree", "bachelor's degree", "master's degree"
    ], help="Trình độ học vấn cao nhất của cha mẹ.")
with col2:
    lunch = st.selectbox("Suất ăn trưa", ["standard", "free/reduced"], help="Loại suất ăn trưa của học sinh.")
    prep = st.selectbox("Khóa luyện thi", ["none", "completed"], help="Học sinh đã hoàn thành khóa luyện thi chưa.")
    reading = st.slider("Điểm Đọc (reading score)", 0, 100, 70, help="Nhập điểm đọc của học sinh.")
    writing = st.slider("Điểm Viết (writing score)", 0, 100, 70, help="Nhập điểm viết của học sinh.")

# Tạo DataFrame đúng tên cột như lúc train
input_df = pd.DataFrame({
    "gender": [gender],
    "race/ethnicity": [race],
    "parental level of education": [parent_edu],
    "lunch": [lunch],
    "test preparation course": [prep],
    "reading score": [reading],
    "writing score": [writing],
})

# =============================
# 3) Dự đoán
# =============================
st.markdown("---")

if st.button("🚀 Dự đoán điểm Toán"):
    try:
        y_pred = float(model.predict(input_df)[0])
        y_show = min(100, max(0, y_pred))

        st.markdown(
            f'<div class="result-box"><p class="result-text">Điểm Toán dự đoán:</p><p class="result-score">{y_show:.2f}</p></div>',
            unsafe_allow_html=True
        )
        st.progress(int(round(y_show)))
        st.info("💡 Lưu ý: Đây là giá trị dự đoán dựa trên mô hình và không phải điểm số thực tế.")
    except Exception as e:
        st.error(
            "❌ Lỗi khi thực hiện dự đoán.\n\n"
            "Có thể tên các cột đầu vào không khớp với dữ liệu lúc huấn luyện mô hình.\n\n"
            f"Chi tiết lỗi: `{e}`"
        )

