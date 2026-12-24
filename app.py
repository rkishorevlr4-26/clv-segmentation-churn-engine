import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, recall_score, precision_score, silhouette_score
import plotly.express as px

st.set_page_config(page_title="CLV Segmentation & Churn Engine", layout="wide")

st.title("🎯 Customer Segmentation (K-Means) & Churn Intervention Engine")
st.markdown("Combines **Unsupervised K-Means RFM Clustering** with **Supervised Logistic Regression** and **Business Threshold Tuning** to target retention budgets only where they drive ROI.")

# --- 1. GENERATE & CACHE DATA ---
@st.cache_data
def load_and_train():
    np.random.seed(42)
    n = 3000
    recency_days = np.random.exponential(scale=45, size=n).astype(int) + 1
    frequency = np.random.poisson(lam=12, size=n) + 1
    monetary = np.round(frequency * np.random.uniform(20, 120, n), 2)
    support_tickets = np.random.poisson(lam=1.5, size=n)

    logit = (
        -2.5
        + 0.035 * recency_days
        - 0.15 * frequency
        + 0.55 * support_tickets
        + np.random.normal(0, 0.5, n)
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churned = (np.random.uniform(0, 1, n) < churn_prob).astype(int)

    df = pd.DataFrame({
        'customer_id': [f"CUST_{1000 + i}" for i in range(n)],
        'recency_days': recency_days,
        'frequency': frequency,
        'monetary': monetary,
        'support_tickets': support_tickets,
        'churned': churned
    })

    # K-Means Clustering (RFM)
    rfm_cols = ['recency_days', 'frequency', 'monetary']
    scaler_rfm = StandardScaler()
    X_rfm_scaled = scaler_rfm.fit_transform(df[rfm_cols])

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_rfm_scaled)
    sil_score = silhouette_score(X_rfm_scaled, df['cluster'])

    # Dynamically name clusters based on Recency & Monetary
    cluster_means = df.groupby('cluster')[['recency_days', 'monetary']].mean()
    at_risk_id = cluster_means['recency_days'].idxmax()
    remaining = [c for c in cluster_means.index if c != at_risk_id]
    champ_id = cluster_means.loc[remaining, 'monetary'].idxmax()
    reg_id = [c for c in remaining if c != champ_id][0]

    segment_map = {
        champ_id: "🏆 Champions",
        reg_id: "🙂 Regulars",
        at_risk_id: "⚠️ At-Risk"
    }
    df['Segment'] = df['cluster'].map(segment_map)

    # Logistic Regression (Churn Prediction)
    ml_cols = ['recency_days', 'frequency', 'monetary', 'support_tickets']
    X_train, X_test, y_train, y_test = train_test_split(
        df[ml_cols], df['churned'], test_size=0.2, random_state=42, stratify=df['churned']
    )

    scaler_ml = StandardScaler()
    X_train_s = scaler_ml.fit_transform(X_train)
    X_test_s = scaler_ml.transform(X_test)

    lr = LogisticRegression(random_state=42)
    lr.fit(X_train_s, y_train)

    test_probs = lr.predict_proba(X_test_s)[:, 1]
    auc = roc_auc_score(y_test, test_probs)

    return df, scaler_rfm, kmeans, segment_map, sil_score, scaler_ml, lr, y_test, test_probs, auc

df, scaler_rfm, kmeans, segment_map, sil_score, scaler_ml, lr, y_test, test_probs, auc = load_and_train()

# --- 2. SIDEBAR CONTROLS ---
st.sidebar.header("🎛️ Churn Threshold & Customer Simulator")
threshold = st.sidebar.slider("Churn Decision Threshold", 0.10, 0.80, 0.35, 0.05)

st.sidebar.markdown("---")
st.sidebar.subheader("Test a Single Customer")
in_recency = st.sidebar.slider("Days Since Last Purchase (Recency)", 1, 200, 65)
in_freq = st.sidebar.slider("Total Orders (Frequency)", 1, 30, 8)
in_monetary = st.sidebar.slider("Total Spend ($ Monetary)", 50, 3000, 950, 50)
in_tickets = st.sidebar.slider("Support Tickets Filed", 0, 8, 3)

# Predict for the simulated customer
cust_rfm = scaler_rfm.transform([[in_recency, in_freq, in_monetary]])
cust_cluster = kmeans.predict(cust_rfm)[0]
cust_segment = segment_map[cust_cluster]

cust_ml = scaler_ml.transform([[in_recency, in_freq, in_monetary, in_tickets]])
cust_prob = lr.predict_proba(cust_ml)[0, 1]
is_high_risk = cust_prob >= threshold

# Threshold metrics on test set
test_preds = (test_probs >= threshold).astype(int)
rec = recall_score(y_test, test_preds)
prec = precision_score(y_test, test_preds)

# --- 3. RETENTION ACTION BANNER ---
st.subheader("1. Real-Time Customer Retention Decision")
if is_high_risk and in_monetary >= 800:
    st.error(f"🚨 **HIGH-VALUE CHURN RISK ({cust_prob:.1%})** | Segment: **{cust_segment}** → **Action:** Trigger 15% Retention Coupon + Priority Support Outreach.")
elif is_high_risk:
    st.warning(f"⚠️ **CHURN RISK ({cust_prob:.1%})** | Segment: **{cust_segment}** → **Action:** Send Automated Win-Back Email (Low-Cost Intervention).")
else:
    st.success(f"✅ **SAFE / RETAINED ({cust_prob:.1%} risk)** | Segment: **{cust_segment}** → **Action:** No Discount Needed (Protect Profit Margin).")

# --- 4. TOP KPI CARDS ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customer Churn Risk", f"{cust_prob:.1%}", f"Threshold: {threshold:.0%}")
c2.metric("Model ROC-AUC", f"{auc:.4f}", f"Silhouette: {sil_score:.3f}")
c3.metric("Churners Caught (Recall)", f"{rec:.1%}", f"at {threshold:.2f} threshold")
c4.metric("Targeting Precision", f"{prec:.1%}", "Test Set (600 users)")

# --- 5. RFM SEGMENT VISUALIZATION ---
st.subheader("2. RFM Customer Segments (K-Means Clustering)")
fig = px.scatter(
    df.sample(800, random_state=42),
    x="recency_days",
    y="monetary",
    color="Segment",
    size="frequency",
    hover_data=["customer_id", "support_tickets", "churned"],
    title="Customer Segments: Recency vs. Monetary Value (Bubble Size = Frequency)",
    color_discrete_map={"🏆 Champions": "#00CC96", "🙂 Regulars": "#636EFA", "⚠️ At-Risk": "#EF553B"}
)
fig.update_layout(height=420, xaxis_title="Recency (Days Since Last Order)", yaxis_title="Monetary (Total Spend $)")
st.plotly_chart(fig, use_container_width=True)

# --- 6. CLUSTER PROFILES TABLE ---
st.subheader("3. Segment Profiles (Averages)")
profile_df = df.groupby("Segment")[['recency_days', 'frequency', 'monetary', 'support_tickets', 'churned']].mean().round(2)
profile_df['churned'] = (profile_df['churned'] * 100).round(1).astype(str) + '%'
profile_df.columns = ['Avg Recency (Days)', 'Avg Frequency', 'Avg Monetary ($)', 'Avg Support Tickets', 'Churn Rate']
st.table(profile_df)
