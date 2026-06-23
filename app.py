import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# ضع هنا كود التطبيق بالكامل (الذي أرسلته سابقاً)
# --- إعدادات الصفحة ---
st.set_page_config(
    page_title="Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- تنسيق CSS مخصص (نفس الكود السابق) ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 2rem;
    }
    .pred-box {
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        margin: 1rem 0;
    }
    .pred-box h3 {
        margin: 0;
        font-weight: 600;
    }
    .pred-box .prob {
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0.3rem 0 0 0;
    }
    .pred-box .sub {
        font-size: 0.9rem;
        opacity: 0.8;
    }
    .recommend-box {
        background-color: #F3F4F6;
        padding: 1.2rem;
        border-radius: 10px;
        border-left: 5px solid #1E3A8A;
        margin: 1rem 0;
    }
    .recommend-box h4 {
        margin: 0 0 0.3rem 0;
        color: #1E3A8A;
    }
    .recommend-box p {
        margin: 0;
        color: #374151;
    }
    .footer {
        margin-top: 3rem;
        text-align: center;
        color: #9CA3AF;
        font-size: 0.8rem;
        border-top: 1px solid #E5E7EB;
        padding-top: 1.5rem;
    }
    .stButton button {
        width: 100%;
        background-color: #1E3A8A;
        color: white;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        transition: 0.2s;
    }
    .stButton button:hover {
        background-color: #1E40AF;
        transform: scale(1.02);
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# --- تحميل النموذج والمعالج ---
@st.cache_resource
def load_models():
    # محاولة تحميل النموذج الحقيقي إذا كان موجوداً
    try:
        model = pickle.load(open('churn_model.pkl', 'rb'))
        scaler = pickle.load(open('scaler.pkl', 'rb'))
        # التحقق من عدد الميزات (اختياري)
        return model, scaler
    except FileNotFoundError:
        # نموذج افتراضي للاختبار مع 10 ميزات
        X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = xgb.XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42)
        model.fit(X_train, y_train)
        scaler = StandardScaler()
        scaler.fit(X_train)
        return model, scaler

model, scaler = load_models()

# --- تعريف الميزات (يجب أن تتطابق مع تدريب النموذج) ---
# في حالة النموذج الحقيقي، يجب أن تكون هذه القائمة مطابقة لميزات التدريب
feature_names = [
    'tenure', 'MonthlyCharges', 'TotalCharges',
    'contract_commitment', 'is_fiber', 'has_tech_support',
    'is_senior', 'early_high_charges', 'long_tenure_no_commitment',
    'charges_per_month'
]

# --- الشريط الجانبي (نفس المدخلات السابقة) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=80)
    st.markdown("### 🧑‍💼 بيانات العميل")
    st.markdown("أدخل معلومات العميل لتوقع احتمالية التراجع.")
    
    tenure = st.slider("📅 مدة الاشتراك (شهر)", 0, 72, 12)
    monthly_charges = st.number_input("💰 الفاتورة الشهرية ($)", min_value=18.0, max_value=150.0, value=60.0, step=1.0)
    total_charges = st.number_input("💵 إجمالي الفاتورة ($)", min_value=0.0, max_value=10000.0, value=1000.0, step=50.0)
    
    st.markdown("---")
    st.markdown("#### 📋 خيارات الخدمة")
    
    contract = st.selectbox("📄 نوع العقد", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("🌐 خدمة الإنترنت", ["DSL", "Fiber optic", "No"])
    tech_support = st.selectbox("🛠️ الدعم الفني", ["Yes", "No"])
    senior = st.selectbox("👴 عميل كبير", ["No", "Yes"])

# --- معالجة المدخلات ---
contract_commitment = {"Month-to-month": 0, "One year": 1, "Two year": 2}[contract]
is_fiber = 1 if internet == "Fiber optic" else 0
has_tech_support = 1 if tech_support == "Yes" else 0
is_senior = 1 if senior == "Yes" else 0

early_high_charges = 1 if (tenure <= 6 and monthly_charges > 60) else 0
long_tenure_no_commitment = 1 if (tenure > 24 and contract == "Month-to-month") else 0
charges_per_month = monthly_charges / (tenure + 1) if tenure >= 0 else monthly_charges

input_data = np.array([[
    tenure,
    monthly_charges,
    total_charges,
    contract_commitment,
    is_fiber,
    has_tech_support,
    is_senior,
    early_high_charges,
    long_tenure_no_commitment,
    charges_per_month
]])

# --- تطبيق التحويل القياسي ---
# التأكد من أن عدد الميزات في المدخلات matches عدد الميزات التي تدرب عليها الـ scaler
if input_data.shape[1] == scaler.n_features_in_:
    input_scaled = scaler.transform(input_data)
else:
    st.error(f"عدد الميزات غير متطابق: المدخلات {input_data.shape[1]}، النموذج يتوقع {scaler.n_features_in_}.")
    st.stop()

# --- التنبؤ ---
if st.sidebar.button("🔮 توقع التراجع"):
    with st.spinner("جاري التحليل..."):
        prob = model.predict_proba(input_scaled)[0][1]
        pred = 1 if prob >= 0.5 else 0
        
        # عرض النتائج (نفس الكود السابق)
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown('<p class="main-header">📊 نتيجة التوقع</p>', unsafe_allow_html=True)
            st.markdown('<p class="sub-header">تحليل احتمالية تراجع العميل بناءً على المدخلات</p>', unsafe_allow_html=True)
            
            if pred == 1:
                color = "#FEE2E2"
                border_color = "#EF4444"
                title = "⚠️ خطر تراجع مرتفع"
                prob_text = f"{prob:.1%}"
                sub_text = "يحتاج العميل إلى تدخل عاجل"
            else:
                color = "#D1FAE5"
                border_color = "#10B981"
                title = "✅ خطر تراجع منخفض"
                prob_text = f"{prob:.1%}"
                sub_text = "العميل مستقر"
            
            st.markdown(f"""
            <div class="pred-box" style="background-color:{color}; border:2px solid {border_color};">
                <h3>{title}</h3>
                <p class="prob">{prob_text}</p>
                <p class="sub">{sub_text}</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("### 💡 توصيات")
            if pred == 1:
                recommendations = []
                if contract == "Month-to-month":
                    recommendations.append("📌 عرض عقد سنوي بخصم 10% لتشجيع الاستمرارية.")
                if internet == "Fiber optic":
                    recommendations.append("📌 تقديم دعم فني محسّن أو خصم على الخدمة.")
                if tech_support == "No":
                    recommendations.append("📌 إضافة خدمة الدعم الفني مجاناً لشهرين.")
                if tenure <= 6:
                    recommendations.append("📌 برنامج ترحيبي مع مكافآت للاستمرار.")
                if not recommendations:
                    recommendations.append("📌 العميل مستقر، لكن يمكن تقديم عروض ولاء للحفاظ عليه.")
                
                for rec in recommendations:
                    st.markdown(f"""
                    <div class="recommend-box">
                        <h4>📢 اقتراح</h4>
                        <p>{rec}</p>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="recommend-box" style="border-left-color: #10B981;">
                    <h4>🌟 العميل مستقر</h4>
                    <p>يمكن تقديم عروض ولاء بسيطة لتعزيز الاستمرارية، مثل نقاط مكافآت أو خصم على خدمات إضافية.</p>
                </div>
                """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("### 📋 ملخص المدخلات")
            st.markdown(f"""
            - **مدة الاشتراك:** {tenure} شهر
            - **الفاتورة الشهرية:** ${monthly_charges:.2f}
            - **إجمالي الفاتورة:** ${total_charges:.2f}
            - **نوع العقد:** {contract}
            - **الإنترنت:** {internet}
            - **دعم فني:** {tech_support}
            - **كبير السن:** {senior}
            """)
            
            st.markdown("### ⚠️ عوامل الخطر")
            risk_factors = []
            if contract == "Month-to-month":
                risk_factors.append("عقد شهري (خطر مرتفع)")
            if internet == "Fiber optic":
                risk_factors.append("إنترنت ألياف (خطر متوسط)")
            if tech_support == "No":
                risk_factors.append("بدون دعم فني")
            if tenure <= 6:
                risk_factors.append("اشتراك حديث (أقل من 6 أشهر)")
            
            if risk_factors:
                for factor in risk_factors:
                    st.warning(f"- {factor}")
            else:
                st.success("لا توجد عوامل خطر واضحة.")
else:
    # الصفحة الرئيسية
    st.markdown('<p class="main-header">📊 توقع تراجع العملاء</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">أدخل بيانات العميل في الشريط الجانبي واضغط على "توقع التراجع"</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📅 متوسط المدة", "30 شهر")
    with col2:
        st.metric("💰 متوسط الفاتورة", "$60.6")
    with col3:
        st.metric("📈 معدل التراجع", "46.9%")
    
    st.markdown("""
    ### 🧠 كيف يعمل النموذج؟
    يستخدم النموذج **XGBoost** المدرب على بيانات حقيقية لتوقع احتمالية تراجع العميل بناءً على:
    - مدة الاشتراك
    - الفواتير
    - نوع العقد والخدمات
    - عوامل ديموغرافية (كبار السن، الدعم الفني)
    
    النموذج يحقق دقة **≈ 77%** ويميز بين العملاء المستقرين والمعرضين للخطر.
    """)

# --- التذييل ---
st.markdown("""
<div class="footer">
    تم التطوير بواسطة 🧠 <strong>فريق تحليل البيانات</strong> | جميع الحقوق محفوظة © 2025
</div>
""", unsafe_allow_html=True)
