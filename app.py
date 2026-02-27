import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ==============================
# 🔥 PAGE CONFIG
# ==============================
st.set_page_config(
    page_title="Customer Churn Dashboard",
    layout="wide"
)

# ==============================
# 🎨 PREMIUM DARK THEME CSS
# ==============================
st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #0E1117;
    color: white;
}

/* Metric numbers */
[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 32px !important;
    font-weight: bold;
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    color: #A0A0A0 !important;
}

/* Headers */
h1, h2, h3 {
    color: #FFFFFF !important;
}

/* Sidebar background */
section[data-testid="stSidebar"] {
    background-color: #111827;
}

/* 🔥 Sidebar text FIX */
section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)

# ==============================
# 📂 LOAD DATA
# ==============================
@st.cache_data
def load_data():
    df = pd.read_csv("Telco_Customer_Churn_Extended_30000.csv")
    return df

df = load_data()

# ==============================
# 🧹 DATA CLEANING
# ==============================
if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.dropna(inplace=True)

# ==============================
# 🏆 TITLE
# ==============================
st.title("📊 Customer Churn Interactive Dashboard")

# ==============================
# 📊 KPI METRICS
# ==============================
total_customers = len(df)
churn_count = (df["Churn"] == "Yes").sum()
churn_rate = churn_count / total_customers * 100

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", total_customers)
col2.metric("Churn Count", churn_count)
col3.metric("Churn Rate (%)", f"{churn_rate:.2f}")

st.divider()

# ==============================
# 🥧 PIE CHART
# ==============================
st.subheader("🥧 Churn Distribution")

fig1, ax1 = plt.subplots()

churn_counts = df["Churn"].value_counts()

ax1.pie(
    churn_counts,
    labels=churn_counts.index,
    autopct="%1.1f%%",
    startangle=90
)
ax1.axis("equal")

st.pyplot(fig1)

# ==============================
# 📊 BAR CHART (Categorical)
# ==============================
st.subheader("📊 Churn by Contract Type")

fig2, ax2 = plt.subplots(figsize=(6,4))
sns.countplot(data=df, x="Contract", hue="Churn", ax=ax2)
plt.xticks(rotation=20)

st.pyplot(fig2)

# ==============================
# 📈 HISTOGRAM (Numerical)
# ==============================
st.subheader("📈 Monthly Charges Distribution")

fig3, ax3 = plt.subplots()
sns.histplot(df["MonthlyCharges"], bins=30, ax=ax3)

st.pyplot(fig3)

# ==============================
# 📦 BOX PLOT
# ==============================
st.subheader("📦 Monthly Charges vs Churn")

fig4, ax4 = plt.subplots()
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=ax4)

st.pyplot(fig4)

# ==============================
# 🔥 CORRELATION HEATMAP
# ==============================
st.subheader("🔥 Correlation Heatmap")

numeric_df = df.select_dtypes(include=np.number)

fig5, ax5 = plt.subplots(figsize=(10,6))
sns.heatmap(numeric_df.corr(), cmap="coolwarm", ax=ax5)

st.pyplot(fig5)

# ==============================
# 🤖 SIDEBAR — PREDICTION (OPTIONAL)
# ==============================
st.sidebar.header("🔮 Quick Info")

st.sidebar.write("""
✅ Built with Machine Learning  
✅ Interactive Visualizations  
✅ Streamlit Dashboard  
""")