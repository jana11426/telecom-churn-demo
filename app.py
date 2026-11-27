import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap

st.set_page_config(page_title="Telecom Churn Retention Triage", layout="wide")
st.title("📡 Telecom Churn Prediction & Retention Triage System")
st.write("Upload Client and Record files to identify high-risk customers, view their top 3 SHAP churn drivers, and prioritize Agent Calls vs. SMS.")

@st.cache_resource
def load_bundle():
    return joblib.load("churn_bundle.pkl")

bundle = load_bundle()
model = bundle["model"]
TRAIN_COLS = bundle["cols"]
CAT_LEVELS = bundle["cats"]
HIGH_BILL_CUTOFF = bundle["cutoff"]

def read_file(uploaded_file):
    if uploaded_file.name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    return pd.read_excel(uploaded_file)

col1, col2 = st.columns(2)
with col1:
    client_file = st.file_uploader("1. Upload Client File (CSV or Excel)", type=["csv", "xlsx", "xls"])
with col2:
    record_file = st.file_uploader("2. Upload Record File (CSV or Excel)", type=["csv", "xlsx", "xls"])

threshold = st.slider("Churn Risk Threshold", min_value=0.50, max_value=0.90, value=0.70, step=0.05)

if st.button("Run Churn Analysis", type="primary"):
    if client_file is None or record_file is None:
        st.warning("Please upload both Client and Record files first.")
    else:
        with st.spinner("Processing customer data and computing SHAP explanations..."):
            client_df = read_file(client_file)
            record_df = read_file(record_file)
            df = pd.merge(client_df, record_df, on="Customer_ID", how="inner")

            # Feature engineering matching training pipeline
            if "mou_Mean" in df.columns and "totmou" in df.columns and "months" in df.columns:
                hist_mou = df["totmou"] / df["months"].replace(0, np.nan)
                df["recent_mou_trend"] = df["mou_Mean"] / hist_mou.replace(0, np.nan)
                df["usage_drop_ratio"] = (hist_mou - df["mou_Mean"]) / hist_mou.replace(0, np.nan)
            if "rev_Mean" in df.columns and "totmrc_Mean" in df.columns:
                df["bill_shock_ratio"] = df["rev_Mean"] / df["totmrc_Mean"].replace(0, np.nan)

            X = df.reindex(columns=TRAIN_COLS).copy()
            for col, levels in CAT_LEVELS.items():
                if col in X.columns:
                    X[col] = pd.Categorical(X[col], categories=levels)

            probs = model.predict_proba(X)[:, 1]
            df["churn_prob"] = probs

            high_risk = df[df["churn_prob"] >= threshold].copy()
            high_risk_X = X.loc[high_risk.index]

            if len(high_risk) == 0:
                st.info("No customers exceeded the selected churn threshold. Try lowering the slider.")
            else:
                # Compute SHAP drivers for high-risk customers
                explainer = shap.TreeExplainer(model.estimators_[0] if hasattr(model, "estimators_") else model)
                shap_vals = explainer.shap_values(high_risk_X)
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[1]

                reasons_1, reasons_2, reasons_3 = [], [], []
                feature_names = list(high_risk_X.columns)
                for row_sv in shap_vals:
                    top_idx = np.argsort(row_sv)[::-1][:3]
                    reasons_1.append(f"{feature_names[top_idx[0]]} (+{row_sv[top_idx[0]]:.2f})")
                    reasons_2.append(f"{feature_names[top_idx[1]]} (+{row_sv[top_idx[1]]:.2f})")
                    reasons_3.append(f"{feature_names[top_idx[2]]} (+{row_sv[top_idx[2]]:.2f})")

                high_risk["Bill_Tier"] = np.where(high_risk["rev_Mean"] >= HIGH_BILL_CUTOFF, "High Bill", "Low/Normal Bill")
                high_risk["Recommended_Action"] = np.where(high_risk["Bill_Tier"] == "High Bill", "Priority Agent Call", "Automated SMS")
                high_risk["Reason_1"] = reasons_1
                high_risk["Reason_2"] = reasons_2
                high_risk["Reason_3"] = reasons_3

                final_df = high_risk[[
                    "Customer_ID", "churn_prob", "rev_Mean", "Bill_Tier",
                    "Recommended_Action", "Reason_1", "Reason_2", "Reason_3"
                ]].sort_values(by=["Recommended_Action", "churn_prob"], ascending=[False, False])

                calls_count = (final_df["Recommended_Action"] == "Priority Agent Call").sum()
                sms_count = (final_df["Recommended_Action"] == "Automated SMS").sum()

                st.subheader("Executive Summary")
                m1, m2, m3 = st.columns(3)
                m1.metric("High-Risk Customers Flagged", f"{len(final_df):,}")
                m2.metric("Priority Agent Calls", f"{calls_count:,}")
                m3.metric("Automated SMS", f"{sms_count:,}")

                # Balanced preview showing both Calls and SMS
                preview_df = pd.concat([
                    final_df[final_df["Recommended_Action"] == "Priority Agent Call"].head(8),
                    final_df[final_df["Recommended_Action"] == "Automated SMS"].head(8)
                ])
                st.subheader("Retention Action Plan Preview (Top Calls & SMS)")
                st.dataframe(preview_df, use_container_width=True)

                csv_bytes = final_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Full Retention Action List (CSV)",
                    data=csv_bytes,
                    file_name="Churn_Retention_Action_List.csv",
                    mime="text/csv"
                )
