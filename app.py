!pip install gradio -q
import gradio as gr
import pandas as pd
import numpy as np
import shap

# Plain-English Mapper matching app.py and XAI cell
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

TRAIN_COLS = X_train_tuned.columns.tolist()
CAT_LEVELS = {col: X_train_tuned[col].cat.categories for col in X_train_tuned.select_dtypes(include=['category']).columns}
HIGH_BILL_CUTOFF = X_train_tuned['rev_Mean'].quantile(0.70)

def preprocess_uploaded_data(client_df, record_df):
    df_new = pd.merge(client_df, record_df, on='Customer_ID', how='inner')
    ids = df_new['Customer_ID'].copy()

    cols_to_drop = ['Customer_ID', 'churn', 'numbcars', 'dwllsize', 'HHstatin', 'ownrent', 'dwlltype', 'lor', 'income', 'adults', 'infobase']
    df_new = df_new.drop(columns=cols_to_drop, errors='ignore')
    if 'hnd_webcap' in df_new.columns:
        df_new['hnd_webcap'] = df_new['hnd_webcap'].fillna('Unknown')

    # Domain feature engineering matching training notebook
    df_new['bill_shock_ratio']  = df_new['rev_Mean'] / (df_new['avg6rev'] + 1)
    df_new['usage_drop_ratio']  = df_new['avgmou'] / (df_new['avg6mou'] + 1)
    df_new['recent_mou_trend']  = df_new['avgmou'] - df_new['avg3mou']
    df_new['recent_rev_trend']  = df_new['rev_Mean'] - df_new['avg3rev']
    df_new['overage_ratio']     = df_new['ovrmou_Mean'] / (df_new['avgmou'] + 1)
    df_new['cost_per_minute']   = df_new['rev_Mean'] / (df_new['avgmou'] + 1)
    df_new['drop_rate']         = df_new['drop_vce_Mean'] / (df_new['totcalls'] + 1)
    df_new['is_inactive']       = (df_new['avgmou'] == 0).astype(int)
    df_new['eqp_to_tenure']     = df_new['eqpdays'] / (df_new['months'] * 30 + 1)
    if 'attempt_Mean' in df_new.columns and 'complete_Mean' in df_new.columns:
        df_new['call_failure_rate'] = (df_new['attempt_Mean'] - df_new['complete_Mean']) / (df_new['attempt_Mean'] + 1)

    df_new['eqp_age_years'] = df_new['eqpdays'] / 365.0
    df_new['is_old_phone']  = (df_new['eqpdays'] > 500).astype(int)
    df_new['tenure_x_eqp']  = df_new['months'] * df_new['eqpdays']
    df_new['rev_per_sub']   = df_new['rev_Mean'] / (df_new['actvsubs'] + 1)

    df_new = df_new.replace([np.inf, -np.inf], np.nan)

    for col in TRAIN_COLS:
        if col not in df_new.columns:
            df_new[col] = np.nan
    df_new = df_new[TRAIN_COLS]

    for col, cats in CAT_LEVELS.items():
        df_new[col] = pd.Categorical(df_new[col].astype(str).replace('nan', 'Unknown'), categories=cats)

    return df_new, ids

def run_churn_demo(client_file, record_file, risk_threshold):
    read_fn = pd.read_excel if client_file.name.endswith(('.xlsx', '.xls')) else pd.read_csv
    client_df = read_fn(client_file.name)

    read_fn_rec = pd.read_excel if record_file.name.endswith(('.xlsx', '.xls')) else pd.read_csv
    record_df = read_fn_rec(record_file.name)

    X_new, ids = preprocess_uploaded_data(client_df, record_df)
    probs = hybrid_model.predict_proba(X_new)[:, 1]

    results = X_new.copy()
    results['Customer_ID'] = ids.values
    results['Churn_Risk_%'] = np.round(probs * 100, 1)

    high_risk = results.loc[probs >= risk_threshold].copy()
    if len(high_risk) == 0:
        return "No customers exceeded the selected churn risk threshold.", pd.DataFrame(), None

    X_hr = high_risk[TRAIN_COLS]
    shap_lgbm = shap.TreeExplainer(hybrid_model.named_estimators_['lgbm'])(X_hr)
    shap_xgb = shap.TreeExplainer(hybrid_model.named_estimators_['xgb'])(X_hr)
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
        strengths.append(
            f"+{combined_shap[i][top_idx[0]]:.2f} / +{combined_shap[i][top_idx[1]]:.2f} / +{combined_shap[i][top_idx[2]]:.2f}"
        )

    high_risk['Top_Reason_1'] = r1
    high_risk['Top_Reason_2'] = r2
    high_risk['Top_Reason_3'] = r3
    high_risk['SHAP_Strength'] = strengths

    # 3-Tier Triage explicitly handling missing rev_Mean as "Unknown Bill"
    bill_conditions = [
        high_risk['rev_Mean'].isna(),
        high_risk['rev_Mean'] >= HIGH_BILL_CUTOFF
    ]
    high_risk['Bill_Tier'] = np.select(
        bill_conditions, ['Unknown Bill', 'High Bill'], default='Low/Normal Bill'
    )
    high_risk['Recommended_Action'] = np.select(
        bill_conditions,
        ['🔍 Verify Account & SMS', '📞 Priority Agent Call'],
        default='💬 Automated SMS'
    )

    high_risk['Monthly_Bill ($)'] = np.round(high_risk['rev_Mean'], 2)

    final_table = high_risk[[
        'Customer_ID', 'Churn_Risk_%', 'Monthly_Bill ($)', 'Bill_Tier',
        'Recommended_Action', 'Top_Reason_1', 'Top_Reason_2', 'Top_Reason_3', 'SHAP_Strength'
    ]].sort_values(by=['Recommended_Action', 'Churn_Risk_%'], ascending=[True, False])

    output_path = "Retention_Action_Plan.csv"
    final_table.to_csv(output_path, index=False)

    calls = (final_table['Bill_Tier'] == 'High Bill').sum()
    sms = (final_table['Bill_Tier'] == 'Low/Normal Bill').sum()
    unknown = (final_table['Bill_Tier'] == 'Unknown Bill').sum()
    summary = (
        f"✅ Flagged {len(final_table)} High-Risk Customers | "
        f"📞 Priority Calls: {calls} | 💬 Automated SMS: {sms} | 🔍 Unknown Bill (Verify): {unknown}"
    )

    return summary, final_table.head(50), output_path

demo = gr.Interface(
    fn=run_churn_demo,
    inputs=[
        gr.File(label="1. Upload Client File (CSV or Excel)"),
        gr.File(label="2. Upload Record File (CSV or Excel)"),
        gr.Slider(minimum=0.50, maximum=0.90, value=0.70, step=0.05, label="Churn Risk Threshold")
    ],
    outputs=[
        gr.Textbox(label="Executive Summary"),
        gr.Dataframe(label="Top 50 Priority Retention Customers (Preview)"),
        gr.File(label="Download Full Retention Action Plan (.CSV)")
    ],
    title="📡 Telecom Churn Prediction & Retention Triage System",
    description="Upload Client and Record files to identify high-risk customers, view plain-English SHAP churn drivers, and triage retention actions."
)

demo.launch(share=True)
