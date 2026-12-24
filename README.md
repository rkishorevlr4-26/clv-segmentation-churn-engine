# 🎯 Customer Segmentation (K-Means) & Churn Intervention Engine

🚀 **Live App:** [Launch Streamlit Dashboard](https://clv-segmentation-churn-engine-rgfv3xr42u4hnywt7wgdye.streamlit.app/)

## 📌 Business Problem
Acquiring new customers is far more expensive than retaining existing ones—yet offering blanket discounts wastes profit margin on loyal buyers who were never going to leave. This project combines **Unsupervised K-Means RFM Clustering** with **Supervised Logistic Regression** and **Business Threshold Tuning** to target retention budgets strictly at high-value, high-risk customers.

## ⚙️ Key Features
* **RFM Customer Segmentation (K-Means):** Standardizes Recency, Frequency, and Monetary features (`StandardScaler`), validates cluster separation via **Silhouette Score**, and dynamically labels customers into **🏆 Champions**, **🙂 Regulars**, and **⚠️ At-Risk**.
* **Churn Propensity Modeling (Logistic Regression):** Predicts exact churn probabilities (`predict_proba`) across 3,000+ customer profiles using behavioral and support-ticket signals, evaluated via **ROC-AUC**.
* **Business Threshold Tuning:** Replaces the rigid `0.50` default cutoff with an interactive threshold slider (default `0.35`), boosting **Recall** to catch more churning customers before they leave.
* **ROI-Driven Action Engine:** Maps customer spend and churn risk to tiered retention actions (*15% Retention Coupon + Priority Support* vs. *Automated Win-Back Email* vs. *No Discount Needed*).

## 🛠️ Tech Stack
* **Language:** Python 3
* **Machine Learning:** Scikit-Learn (`StandardScaler`, `KMeans`, `LogisticRegression`, `roc_auc_score`, `silhouette_score`)
* **Data & Visualization:** Pandas, NumPy, Plotly
* **Deployment:** Streamlit Community Cloud

## ▶️ Run Locally
```bash
git clone [https://github.com/YOUR_USERNAME/clv-segmentation-churn-engine.git](https://github.com/YOUR_USERNAME/clv-segmentation-churn-engine.git)
cd clv-segmentation-churn-engine
pip install -r requirements.txt
streamlit run app.py
