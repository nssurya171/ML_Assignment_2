
#  Bank Marketing Classification – Machine Learning Deployment

## 1️ Problem Statement

The objective of this project is to predict whether a customer will subscribe to a term deposit based on direct marketing campaign data.

This is a **binary classification problem**, where the target variable indicates:

* `1` → Customer subscribed
* `0` → Customer did not subscribe

The goal is to build multiple classification models, evaluate their performance using standard metrics, and deploy the best-performing models through an interactive Streamlit web application.

---

## 2️ Dataset Description

The dataset used is the **Bank Marketing Dataset** from the UCI Machine Learning Repository.

* **Total Instances:** 45,211
* **Total Input Features:** 16
* **Target Variable:** `y` (Subscription – Yes/No)
* **Problem Type:** Binary Classification

The dataset includes customer demographic information and campaign-related attributes such as:

* Age
* Job
* Marital status
* Education
* Account balance
* Contact type
* Campaign duration
* Previous campaign outcomes

The dataset was split into **80% training and 20% testing** for evaluation.

Categorical features were label encoded, and numerical features were standardized where required.

---

## 3️ Models Implemented

The following six classification models were implemented on the same dataset:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Naive Bayes (Gaussian)
5. Random Forest (Ensemble Model)
6. XGBoost (Ensemble Model)

---

## 4️ Evaluation Metrics Comparison

All models were evaluated using the following metrics:

* Accuracy
* AUC Score
* Precision
* Recall
* F1 Score
* Matthews Correlation Coefficient (MCC)

###  Comparison Table

| ML Model            | Accuracy | AUC    | Precision | Recall | F1 Score | MCC    |
| ------------------- | -------- | ------ | --------- | ------ | -------- | ------ |
| Logistic Regression | 0.8879   | 0.8700 | 0.5970    | 0.2172 | 0.3185   | 0.3134 |
| Decision Tree       | 0.8946   | 0.8488 | 0.5986    | 0.3841 | 0.4679   | 0.4250 |
| KNN                 | 0.8912   | 0.8260 | 0.5859    | 0.3346 | 0.4259   | 0.3885 |
| Naive Bayes         | 0.8289   | 0.8107 | 0.3440    | 0.4610 | 0.3940   | 0.3012 |
| Random Forest       | 0.9005   | 0.9245 | 0.6351    | 0.4115 | 0.4994   | 0.4600 |
| XGBoost             | 0.9081   | 0.9285 | 0.6562    | 0.5005 | 0.5679   | 0.5234 |

---

## 5️ Observations

| Model               | Observation                                                                                                                    |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Logistic Regression | Provides a strong baseline model with good accuracy but low recall, indicating difficulty in identifying positive class cases. |
| Decision Tree       | Improves recall compared to Logistic Regression but has slightly lower AUC.                                                    |
| KNN                 | Balanced performance but computationally heavier for large datasets.                                                           |
| Naive Bayes         | Higher recall but lower precision, leading to more false positives.                                                            |
| Random Forest       | Improved stability and higher AUC compared to single Decision Tree. Handles non-linearity effectively.                         |
| XGBoost             | Best overall performing model with highest AUC and MCC, providing strong balance between precision and recall.                 |


---

## 6️ Streamlit Web Application Features

The deployed Streamlit application includes:

* ✅ CSV dataset upload (test dataset)
* ✅ Model selection dropdown
* ✅ Automatic prediction
* ✅ Display of evaluation metrics
* ✅ Confusion matrix visualization

---

## 7️ Deployment

The application is deployed using **Streamlit Community Cloud**.

* 🔗 GitHub Repository: https://github.com/nssurya171/ML_Assignment_2.git
* 🔗 Live Streamlit App: https://gcftpgymuoeynwwqvkgc4a.streamlit.app/

---

