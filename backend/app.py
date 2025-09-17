import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="wide")


st.markdown(
    """
    <style>
    .title {
        font-size: 50px;
        text-align: center;
        color: #4CAF50;
    }
    .subtitle {
        font-size: 20px;
        text-align: center;
        color: #555;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown('<p class="title">🩺 Diabetes Prediction App</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Enter the patient details below to predict the risk of diabetes.</p>', unsafe_allow_html=True)

# ✅ Load and prepare the dataset
DATA_PATH = r"D:\MCA__Project\diabetes_dataset_50000.csv"

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    X = data.drop("Outcome", axis=1)
    y = data["Outcome"]

    # 🔥 Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ✅ Standardize the data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler

# 🎯 Train and save the model
def train_model(X_train, y_train):
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(16, activation='relu', input_shape=(8,)),
        tf.keras.layers.Dense(8, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=1)

    # ✅ Save the model
    model.save(r"D:\MCA__Project\diabetes_model.keras")
    return model

# ✅ Load or train the model
st.write("Loading model...")
try:
    model = tf.keras.models.load_model(r"D:\MCA__Project\diabetes_model.keras")
    st.success("Model loaded successfully! 🚀")
except Exception as e:
    st.warning("No saved model found. Training a new model...")
    X_train, X_test, y_train, y_test, scaler = load_data()
    model = train_model(X_train, y_train)
    st.success("Model trained and saved! ✅")

# 🎛️ Sidebar for user inputs
st.sidebar.header("🔍 Patient Details")

pregnancies = st.sidebar.slider("Pregnancies", 0, 15, 2)
glucose = st.sidebar.slider("Glucose Level", 50, 200, 120)
blood_pressure = st.sidebar.slider("Blood Pressure", 60, 180, 90)
skin_thickness = st.sidebar.slider("Skin Thickness", 0, 100, 20)
insulin = st.sidebar.slider("Insulin Level", 0, 300, 100)
bmi = st.sidebar.slider("BMI", 10.0, 50.0, 25.0)
dpf = st.sidebar.slider("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
age = st.sidebar.slider("Age", 10, 100, 35)

# 🛠️ Button for Prediction
if st.sidebar.button("Predict"):
    # ✅ Prepare input data with 8 features
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])

    # ⚙️ Apply the same scaling as the training data
    _, _, _, _, scaler = load_data()
    input_data = scaler.transform(input_data)

    # 🔥 Make predictions
    prediction = model.predict(input_data)

    # ✅ Display the result
    st.subheader("🔎 Prediction Result:")
    
    if prediction[0][0] > 0.5:
        st.error("⚠️ High Risk of Diabetes")
    else:
        st.success("✅ Low Risk of Diabetes")

    # 📊 Visualization of patient data
    st.subheader("📈 Patient Data Overview")
    chart_data = pd.DataFrame(
        {
            "Metric": ["Pregnancies", "Glucose", "Blood Pressure", "Skin Thickness", "Insulin", "BMI", "DPF", "Age"],
            "Value": [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]
        }
    )
    st.bar_chart(chart_data.set_index("Metric"))

# ✨ Footer
st.markdown("---")
st.markdown("🛠️ **Developed by Praveen Mamuduru** | Powered by TensorFlow & Streamlit 🚀")
