import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# Load the trained models
def load_model(model_file):
    with open(model_file, 'rb') as f:
        return pickle.load(f)

lr_model = load_model('linear_regression_model.pkl')
rf_model = load_model('random_forest_model.pkl')
xgb_model = load_model('xgboost_model.pkl')

# Streamlit app
st.title("LDL Cholesterol Prediction ( mmol/L")
st.write("Enter Cholesterol (CHOL), Triglycerides (TG), and HDL values in mmol/L to predict LDL.")

# Input fields
chol = st.number_input("Cholesterol (CHOL)", min_value=0.0, step=0.01)
tg = st.number_input("Triglycerides (TG)", min_value=0.0, step=0.01)
hdl = st.number_input("HDL", min_value=0.0, step=0.01)

# Prediction button
if st.button("Predict LDL"):
    input_data = pd.DataFrame([[chol, tg, hdl]], columns=['CHOL', 'TG', 'HDL'])
    
    # Predictions
    lr_pred = lr_model.predict(input_data)[0]
    rf_pred = rf_model.predict(input_data)[0]
    xgb_pred = xgb_model.predict(input_data)[0]
    
    # Display results
    st.write(f"Linear Regression Prediction: {lr_pred:.2f}")
    st.write(f"Random Forest Prediction: {rf_pred:.2f}")
    st.write(f"XGBoost Prediction: {xgb_pred:.2f}")
    
    # Visualization
    predictions = [lr_pred, rf_pred, xgb_pred]
    models = ['Linear Regression', 'Random Forest', 'XGBoost']
    
    fig, ax = plt.subplots()
    sns.barplot(x=models, y=predictions, ax=ax)
    ax.set_ylabel("Predicted LDL")
    ax.set_title("LDL Predictions by Model")
    st.pyplot(fig)


