import streamlit as st
import pandas as pd
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

st.set_page_config(page_title="Bank Marketing ML App")

st.title("Bank Marketing Classification App")
st.write("Upload a CSV test dataset (same format as training data).")

# Upload CSV
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

# Model selection
model_name = st.selectbox(
    "Select Model",
    ["Logistic Regression", "Decision Tree", "KNN",
     "Naive Bayes", "Random Forest", "XGBoost"]
)

# Load precomputed metrics
results_df = pd.read_csv("models/model_results.csv", index_col=0)

if model_name in results_df.index:
    st.subheader("Evaluation Metrics (Test Set)")

    row = results_df.loc[model_name]

    st.write(f"Accuracy: {row['Accuracy']:.4f}")
    st.write(f"Precision: {row['Precision']:.4f}")
    st.write(f"Recall: {row['Recall']:.4f}")
    st.write(f"F1 Score: {row['F1 Score']:.4f}")
    st.write(f"AUC Score: {row['AUC']:.4f}")
    st.write(f"MCC Score: {row['MCC']:.4f}")


if uploaded_file:

    df = pd.read_csv(uploaded_file, sep=";")

    # Load encoders
    label_encoders = joblib.load("models/label_encoders.pkl")

    for col in label_encoders:
        if col in df.columns:
            df[col] = label_encoders[col].transform(df[col])

    if "y" not in df.columns:
        st.error("Uploaded dataset must contain target column 'y'")
        st.stop()

    X = df.drop("y", axis=1)
    y = df["y"]

    model = joblib.load(f"models/{model_name}.pkl")
    scaler = joblib.load("models/scaler.pkl")

    if model_name in ["Logistic Regression", "KNN"]:
        X = scaler.transform(X)

    y_pred = model.predict(X)

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y, y_pred)

    fig, ax = plt.subplots()
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No", "Yes"],
        yticklabels=["No", "Yes"]
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    st.pyplot(fig)
