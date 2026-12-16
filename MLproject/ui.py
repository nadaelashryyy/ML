import requests
import streamlit as st

REGRESSION_URL = "http://localhost:8000/predict/regression"
CLASSIFICATION_URL = "http://localhost:8000/predict/classification"

st.title("Laptop Predictor")  
st.write("Enter the laptop specs")  

tab_reg, tab_clf = st.tabs(["Price (Linear Regression)", "Performance (Logistic Regression)"])

# ============================ Regression ============================

with tab_reg:
    with st.form("regression_form"):  
        age = st.number_input("Age", min_value=0.01, value=2.0)  
        ram = st.number_input("RAM", min_value=0.01, value=8.0)
        storage = st.number_input("Storage", min_value=0.01, value=512.0)
        cpu = st.number_input("CPU_Score", min_value=0.01, max_value=10.0, value=6.0)

        submitted = st.form_submit_button("Predict Price")

    if submitted:
        payload = {
            "Age": age,
            "RAM": ram,
            "Storage": storage,
            "CPU_Score": cpu,
        }

        try:
            response = requests.post(REGRESSION_URL, json=payload, timeout=10)
            response.raise_for_status()
            st.success(f"Predicted Price: {response.json()['price']}")
        except requests.exceptions.RequestException as e:
            st.error(f"API error: {e}")

# =========================== Classification ===========================

with tab_clf:
    with st.form("classification_form"):
        ram_c = st.number_input("RAM", min_value=0.01, value=16.0, key="c_ram")
        storage_c = st.number_input("Storage", min_value=0.01, value=512.0, key="c_storage")
        cpu_c = st.number_input("CPU_Score", min_value=0.01, max_value=10.0, value=7.0, key="c_cpu")
        battery = st.number_input("Battery", min_value=0.01, max_value=10.0, value=6.0, key="c_battery")
        screen = st.number_input("Screen_Size", min_value=0.01, value=15.0, key="c_screen")
        weight = st.number_input("Weight", min_value=0.01, value=2.0, key="c_weight")
        price = st.number_input("Price", min_value=0.01, value=30.0, key="c_price")

        submitted_c = st.form_submit_button("Predict Performance")

    if submitted_c:
        payload = {
            "RAM": ram_c,
            "Storage": storage_c,
            "CPU_Score": cpu_c,
            "Battery": battery,
            "Screen_Size": screen,
            "Weight": weight,
            "Price": price,
        }

        try:
            response = requests.post(CLASSIFICATION_URL, json=payload, timeout=10)
            response.raise_for_status()
            result = response.json()
            st.success(f"Performance: {result['performance']}")
            st.write(f"Probability of Good: {result['probability_good']:.2%}")
        except requests.exceptions.RequestException as e:
            st.error(f"API error: {e}")