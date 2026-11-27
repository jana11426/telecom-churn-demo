import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap

st.set_page_config(page_title="Telecom Churn Retention Triage", layout="wide")
st.title("📡 Telecom Churn Prediction & Retention Triage System")
st.write("Upload Client and Record files to identify high-risk customers, translate their top 3 SHAP churn drivers into plain English, and triage retention actions.")

REASON_MAPPER = {
    "change_mou": "Minutes of use dropped sharply",
    "change_rev": "Bill changed recently",
    "totmrc_Mean": "High monthly plan charge",
    "uniqsubs": "Many subscribers on the account",
    "actvsubs": "Active subscriber lines on account",
    "eqpdays": "Aging handset / old device",
    "eqp_age_years": "Aging handset (years)",
    "is_old_phone": "Device older than 500 days",
    "tenure_x_eqp": "Long tenure with aging device",
    "eqp_to_tenure": "Device age relative to tenure",
    "months": "Customer account tenure",
    "mou_Mean": "Average monthly call minutes",
    "avgmou": "Overall average monthly minutes",
    "avg3mou": "3-month average call minutes",
    "avg6mou": "6-month average call minutes",
    "rev_Mean": "Monthly bill amount",
    "rev_per_sub": "Monthly spend per active line",
    "bill_shock_ratio": "Sudden monthly bill spike",
    "recent_rev_trend": "Recent 3-month bill increase",
    "usage_drop_ratio": "Drop in usage vs. 6-month baseline",
    "recent_mou_trend": "Recent 3-month drop in call minutes",
    "overage_ratio": "High out-of-plan overage minutes",
    "ovrmou_Mean": "Overage minutes used",
    "cost_per_minute": "High effective cost per minute",
    "drop_vce_Mean": "Frequent dropped voice calls",
    "drop_rate": "High dropped-call rate",
    "call_failure_rate": "High failed call attempt rate",
    "custcare_Mean": "Customer care call frequency",
    "hnd_price": "Handset price tier",
    "hnd_webcap": "Handset web capability",
    "area": "Geographic market region",
    "crclscod": "Credit risk class",
    "asl_flag": "Account spending limit status",
    "prizm_social_one": "Customer lifestyle segment",
    "ethnic": "Demographic segment",
    "marital": "Marital status"
}

def translate_feature(feat_name):
    return REASON_MAPPER.get(feat_name, feat_name.replace("_", " ").capitalize())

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

def preprocess_uploaded_data(client_df, record_df):
    df_new = pd.merge(client_df, record_df, on="Customer_ID", how="inner")
    ids = df_new["Customer_ID"].copy()

    cols_to_drop = ["Customer_ID", "churn", "numbcars", "dwllsize", "HHstatin", "ownrent", "dwlltype", "lor", "income", "adults", "infobase"]
    df_new = df_new.drop(columns=cols_to_drop, errors="ignore")
    if "hnd_webcap" in df_new.columns:
        df_new["hnd_webcap"] = df_new["hnd_webcap"].fillna("Unknown")

    df_new["bill_shock_ratio"]  = df_new["rev_Mean"] / (df_new["avg6rev"] + 1)
    df_new["usage_drop_ratio"]  = df_new["avgmou"] / (df_new["avg6mou"] + 1)
    df_new["recent_mou_trend"]  = df_new["avgmou"] - df_new["avg3mou"]
    df_new["recent_rev_trend"]  = df_new["rev_Mean"] - df_new["avg3rev"]
    df_new["overage_ratio"]     = df_new["ovrmou_Mean"] / (df_new["avgmou"] + 1)
    df_new["cost_per_minute"]   = df_new["rev_Mean"] / (df_new["avgmou"] + 1)
    df_new["drop_rate"]         = df_new["drop_vce_Mean"] / (df_new["totcalls"] + 1)
    df_new["is_inactive"]       = (df_new["avgmou"] == 0).astype(int)
    df_new["eqp_to_tenure"]     = df_new["eqpdays"] / (df_new["months"] * 30 + 1)
    if "attempt_Mean" in df_new.columns and "complete_Mean" in df_new.columns:
        df_new["call_failure_rate"] = (df_new["attempt_Mean"] - df_new["complete_Mean"]) / (df_new["attempt_Mean"] + 1)

    df_new["eqp_age_years"] = df_new["eqpdays"] / 365.0
    df_new["is_old_phone"]  = (df_new["eqpdays"] > 500).astype(int)
    df_new["tenure_x_eqp"]  = df_new["months"] * df_new["eqpdays"]
    df_new["rev_per_sub"]   = df_new["rev_Mean"] / (df_new["actvsubs"] + 1)

    df_new = df_new.replace([np.inf, -np.inf], np.nan)

    for col in TRAIN_COLS:
        if col not in df_new.columns:
            df_new[col] = np.nan
    df_new = df_new[TRAIN_COLS]

    for col, cats in CAT_LEVELS.items():
        df_new[col] = pd.Categorical(df_new[col].astype(str).replace("nan", "Unknown"), categories=cats)

    return df_new, ids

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
        with st.spinner("Scoring customers and generating plain-English SHAP explanations..."):
            client_df = read_file(client_file)
            record_df = read_file(record_file)
            X_new, ids = preprocess_uploaded_data(client_df, record_df)

            probs = model.predict_proba(X_new)[:, 1]
            results = X_new.copy()
            results["Customer_ID"] = ids.values
            results["churn_prob"] = probs

            high_risk = results.loc[results["churn_prob"] >= threshold].copy()
            if len(high_risk) == 0:
                st.info("No customers exceeded the selected churn threshold. Try lowering the slider.")
            else:
                X_hr = high_risk[TRAIN_COLS]
                shap_lgbm = shap.TreeExplainer(model.named_estimators_["lgbm"])(X_hr)
                shap_xgb = shap.TreeExplainer(model.named_estimators_["xgb"])(X_hr)
                if len(shap_lgbm.shape) == 3:
                    shap_lgbm = shap_lgbm[:, :, 1]
                combined_shap = (shap_lgbm.values + shap_xgb.values) / 2.0
                feat_names = np.array(TRAIN_COLS)

                r1, r2, r3, strengths = [], [], [], []
                for i in range(len(X_hr)):
                    top_idx = np.argsort(combined_shap[i])[::-1][:3]
                    r1.append(translate_feature(feat_names[top_idx[0]]))
                    r2.append(translate_feature(feat_names[top_idx[1]]))
                    r3.append(translate_feature(feat_names[top_idx[2]]))
                    s_str = f"+{combined_shap[i][top_idx[0]]:.2f} / +{combined_shap[i][top_idx[1]]:.2f} / +{combined_shap[i][top_idx[2]]:.2f}"
                    strengths.append(s_str)

                high_risk["Reason_1"] = r1
                high_risk["Reason_2"] = r2
                high_risk["Reason_3"] = r3
                high_risk["SHAP_Strength"] = strengths

                bill_conditions = [
                    high_risk["rev_Mean"].isna(),
                    high_risk["rev_Mean"] >= HIGH_BILL_CUTOFF
                ]
                high_risk["Bill_Tier"] = np.select(
                    bill_conditions, ["Unknown Bill", "High Bill"], default="Low/Normal Bill"
                )
                high_risk["Recommended_Action"] = np.select(
                    bill_conditions,
                    ["Verify Account & SMS", "Priority Agent Call"],
                    default="Automated SMS"
                )

                high_risk["Monthly_Bill ($)"] = high_risk["rev_Mean"].round(2)
                high_risk["Churn_Risk_%"] = (high_risk["churn_prob"] * 100).round(1)

                final_df = high_risk[[
                    "Customer_ID", "Churn_Risk_%", "Monthly_Bill ($)", "Bill_Tier",
                    "Recommended_Action", "Reason_1", "Reason_2", "Reason_3", "SHAP_Strength"
                ]].sort_values(by=["Recommended_Action", "Churn_Risk_%"], ascending=[True, False])

                calls_count = (final_df["Bill_Tier"] == "High Bill").sum()
                sms_count = (final_df["Bill_Tier"] == "Low/Normal Bill").sum()
                unknown_count = (final_df["Bill_Tier"] == "Unknown Bill").sum()

                st.subheader("Executive Summary")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("High-Risk Flagged", f"{len(final_df):,}")
                m2.metric("Priority Agent Calls", f"{calls_count:,}")
                m3.metric("Automated SMS", f"{sms_count:,}")
                m4.metric("Unknown Bill (Verify)", f"{unknown_count:,}")

                st.caption(
                    f"**Triage Rule:** Customers in the top 30% of monthly spend (`>= ${HIGH_BILL_CUTOFF:.2f}`) receive a **Priority Agent Call**; "
                    "standard-spend customers receive an **Automated SMS**; customers with missing billing records (`Unknown Bill`) are routed to **Verify Account & SMS** so unbilled/corrupt accounts do not waste call-center capacity."
                )

                preview_df = pd.concat([
                    final_df[final_df["Bill_Tier"] == "High Bill"].head(8),
                    final_df[final_df["Bill_Tier"] == "Low/Normal Bill"].head(6),
                    final_df[final_df["Bill_Tier"] == "Unknown Bill"].head(4)
                ])
                st.subheader("Retention Action Plan Preview")
                st.dataframe(preview_df, use_container_width=True)

                csv_bytes = final_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Full Retention Action List (CSV)",
                    data=csv_bytes,
                    file_name="Churn_Retention_Action_List.csv",
                    mime="text/csv"
                )
