"""
Smart Healthcare – Enhancing Early Disease Detection for Better Healthcare
B.Tech Final Year Project

Run:  streamlit run streamlit_app.py
"""
# ── Standard library ──────────────────────────────────────────
import warnings, io
from datetime import datetime
warnings.filterwarnings("ignore")

# ── Third-party ───────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import joblib

# ── sklearn (lightweight — no heavy ensemble imports at top) ───
from risk import HIGH_RISK, override_d, override_h, override_s, positive_class, risk_level, shap_base
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    f1_score, recall_score, classification_report,
)

# ═══════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ═══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Smart Healthcare – Enhancing Early Disease Detection for Better Healthcare",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════
#  GLOBAL CSS
# ═══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:linear-gradient(135deg,#0a0e1a 0%,#0d1421 50%,#0a0f1e 100%);color:#e2e8f0;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d1525,#0a1020);border-right:1px solid #1e3050;}
section[data-testid="stSidebar"] *{color:#cbd5e1 !important;}
[data-testid="stMetric"]{background:linear-gradient(135deg,#0d1f35,#0a1628);border:1px solid #1e3a5f;border-radius:16px;padding:16px;}
[data-testid="stMetricLabel"]{color:#64748b !important;font-size:12px !important;}
[data-testid="stMetricValue"]{color:#38bdf8 !important;font-size:24px !important;font-weight:700 !important;}
.stButton>button{background:linear-gradient(135deg,#1d4ed8,#1e40af);color:white !important;border:none;border-radius:12px;padding:12px 28px;font-weight:600;font-size:15px;transition:all .3s;width:100%;}
.stButton>button:hover{background:linear-gradient(135deg,#2563eb,#1d4ed8);transform:translateY(-2px);box-shadow:0 8px 25px rgba(37,99,235,.4);}
.stNumberInput>div>div>input,.stSelectbox>div>div{background:#0d1f35 !important;border:1px solid #1e3a5f !important;border-radius:10px !important;color:#e2e8f0 !important;}
.stTabs [data-baseweb="tab-list"]{background:#0d1525;border-radius:12px;padding:4px;gap:4px;}
.stTabs [data-baseweb="tab"]{background:transparent;color:#64748b;border-radius:9px;font-weight:500;}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,#1d4ed8,#1e40af) !important;color:white !important;}
.stSuccess{background:rgba(34,197,94,.1) !important;border:1px solid rgba(34,197,94,.3) !important;border-radius:12px !important;}
.stError{background:rgba(239,68,68,.1) !important;border:1px solid rgba(239,68,68,.3) !important;border-radius:12px !important;}
.stWarning{background:rgba(245,158,11,.1) !important;border:1px solid rgba(245,158,11,.3) !important;border-radius:12px !important;}
.stInfo{background:rgba(59,130,246,.1) !important;border:1px solid rgba(59,130,246,.3) !important;border-radius:12px !important;}
.stDataFrame{border-radius:12px;overflow:hidden;}
hr{border-color:#1e3050;}
h1,h2,h3{color:#f1f5f9 !important;}
p,li{color:#cbd5e1;}
@keyframes pulseRed{0%,100%{box-shadow:0 0 0 0 rgba(239,68,68,.7);}70%{box-shadow:0 0 0 14px rgba(239,68,68,0);}}
@keyframes pulseGreen{0%,100%{box-shadow:0 0 0 0 rgba(34,197,94,.5);}70%{box-shadow:0 0 0 10px rgba(34,197,94,0);}}
</style>
""", unsafe_allow_html=True)

plt.rcParams.update({
    "figure.facecolor":"#0a0e1a","axes.facecolor":"#0d1525",
    "axes.edgecolor":"#1e3050","axes.labelcolor":"#94a3b8",
    "xtick.color":"#64748b","ytick.color":"#64748b",
    "text.color":"#e2e8f0","grid.color":"#1e3050","grid.alpha":.5,
})

# ═══════════════════════════════════════════════════════════════
#  SESSION STATE
# ═══════════════════════════════════════════════════════════════
if "history" not in st.session_state:
    st.session_state["history"] = []

# ═══════════════════════════════════════════════════════════════
#  CLINICAL CONSTANTS
# ═══════════════════════════════════════════════════════════════
RISK_CFG = {
    0: ("#22c55e","#052e16","✅ Low Risk",   "Continue maintaining a healthy lifestyle. Annual checkup recommended."),
    1: ("#f59e0b","#1c1008","⚠️ Medium Risk","Consult a doctor soon and monitor key parameters regularly."),
    2: ("#ef4444","#1f0707","🚨 High Risk",  "Seek immediate medical consultation. Do not delay."),
}

RANGES = {
    "Pregnancies":             ("Count",  "0–17",        "Higher = gestational risk"),
    "Glucose":                 ("mg/dL",  "70–99 fasting","Pre-diabetic 100–125  |  Diabetic ≥126"),
    "BloodPressure":           ("mmHg",   "60–80 diast.", "High ≥90"),
    "SkinThickness":           ("mm",     "10–40",        "Obesity marker if >40"),
    "Insulin":                 ("µU/mL",  "2–25 fasting", "Resistance if >25 with normal glucose"),
    "BMI":                     ("kg/m²",  "18.5–24.9",    "Overweight 25–30  |  Obese ≥30"),
    "DiabetesPedigreeFunction":("Score",  "0.0–2.42",     "Higher = stronger family history"),
    "Age":                     ("Years",  "—",            "Risk rises sharply after 45"),
    "trestbps":                ("mmHg",   "<120 systolic","Stage 1 HT 130–139  |  Stage 2 ≥140"),
    "chol":                    ("mg/dL",  "<200",         "Borderline 200–239  |  High ≥240"),
    "thalach":                 ("bpm",    "60–100 rest",  "Max stress ≈ 220 − age"),
    "oldpeak":                 ("mm",     "0",            "Larger = more ischemia"),
    "avg_glucose_level":       ("mg/dL",  "70–140",       "Diabetic range ≥126"),
    "bmi":                     ("kg/m²",  "18.5–24.9",    "Obese ≥30"),
}

# ═══════════════════════════════════════════════════════════════
#  LOAD ALL MODELS  (cached — instant after first load)
# ═══════════════════════════════════════════════════════════════
@st.cache_resource
def load_models():
    try:
        D = (joblib.load("diabetes_model_v2.pkl"),
             joblib.load("diabetes_scaler.pkl"),
             joblib.load("diabetes_features.pkl"),
             joblib.load("diabetes_metrics.pkl"),
             joblib.load("diabetes_comparison.pkl"))
        H = (joblib.load("heart_model_v2.pkl"),
             joblib.load("heart_scaler.pkl"),
             joblib.load("heart_encoders.pkl"),
             joblib.load("heart_features.pkl"),
             joblib.load("heart_metrics.pkl"),
             joblib.load("heart_comparison.pkl"))
        S = (joblib.load("stroke_model_v2.pkl"),
             joblib.load("stroke_scaler_v2.pkl"),
             joblib.load("stroke_encoders.pkl"),
             joblib.load("stroke_features.pkl"),
             joblib.load("stroke_metrics.pkl"),
             joblib.load("stroke_comparison.pkl"))
        return D, H, S, True
    except Exception as e:
        return None, None, None, str(e)

# ═══════════════════════════════════════════════════════════════
#  DATA LOADERS  (cached)
# ═══════════════════════════════════════════════════════════════
@st.cache_resource
def load_diabetes():
    df = pd.read_csv("diabetes.csv")
    for c in ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]:
        df[c] = df[c].replace(0,np.nan).fillna(df[c].median())
    df["Glucose_BMI"]    = df["Glucose"]*df["BMI"]/100
    df["Age_DPF"]        = df["Age"]*df["DiabetesPedigreeFunction"]
    df["Insulin_ratio"]  = df["Insulin"]/(df["Glucose"]+1)
    df["BP_BMI"]         = df["BloodPressure"]*df["BMI"]/100
    df["Glucose_sq"]     = df["Glucose"]**2/10000
    df["BMI_sq"]         = df["BMI"]**2/1000
    df["Age_BMI"]        = df["Age"]*df["BMI"]/1000
    return df

@st.cache_resource
def load_heart():
    df = pd.read_csv("heart__1_.csv").drop_duplicates().reset_index(drop=True)
    for c in ["sex","cp","fbs","restecg","exang","slope","thal"]:
        df[c] = LabelEncoder().fit_transform(df[c].astype(str))
    df["age_thalach"]   = df["age"]*df["thalach"]/1000
    df["chol_age"]      = df["chol"]*df["age"]/1000
    df["bp_chol_risk"]  = df["trestbps"]/120+df["chol"]/200
    df["oldpeak_age"]   = df["oldpeak"]*df["age"]/100
    df["thalach_ratio"] = df["thalach"]/(df["age"]+1)
    return df

@st.cache_resource
def load_stroke():
    df = pd.read_csv("healthcare-dataset-stroke-data.csv")
    df["bmi"] = df["bmi"].fillna(df["bmi"].median())
    df = df[df["gender"]!="Other"].reset_index(drop=True)
    if "id" in df.columns: df = df.drop("id",axis=1)
    for c in ["gender","ever_married","work_type","Residence_type","smoking_status"]:
        df[c] = LabelEncoder().fit_transform(df[c].astype(str))
    df["age_glucose"] = df["age"]*df["avg_glucose_level"]/1000
    df["bmi_age"]     = df["bmi"]*df["age"]/100
    df["glucose_bmi"] = df["avg_glucose_level"]*df["bmi"]/100
    df["age_hypert"]  = df["age"]*df["hypertension"]
    df["age_hd"]      = df["age"]*df["heart_disease"]
    df["age_sq"]      = df["age"]**2/1000
    df["hypert_hd"]   = df["hypertension"]*df["heart_disease"]
    return df

# ═══════════════════════════════════════════════════════════════
#  UI COMPONENTS
# ═══════════════════════════════════════════════════════════════
def card(title, value, color="#38bdf8", icon=""):
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#0d1f35,#0a1628);border:1px solid #1e3a5f;
    border-radius:16px;padding:18px;text-align:center;margin:4px 0">
      <div style="font-size:24px;margin-bottom:5px">{icon}</div>
      <div style="font-size:12px;color:#64748b;font-weight:500;margin-bottom:3px">{title}</div>
      <div style="font-size:20px;font-weight:700;color:{color}">{value}</div>
    </div>""", unsafe_allow_html=True)

def section_hdr(title, sub="", icon=""):
    st.markdown(f"""
    <div style="margin:8px 0 20px 0">
      <div style="display:flex;align-items:center;gap:12px;margin-bottom:4px">
        <span style="font-size:26px">{icon}</span>
        <span style="font-size:21px;font-weight:700;color:#f1f5f9">{title}</span>
      </div>
      <div style="font-size:12px;color:#64748b;margin-left:38px">{sub}</div>
      <div style="height:2px;background:linear-gradient(90deg,#1d4ed8,transparent);margin-top:8px;border-radius:2px"></div>
    </div>""", unsafe_allow_html=True)

def risk_badge(level):
    color, bg, label, msg = RISK_CFG[level]
    anim = "animation:pulseRed 1.8s infinite;" if level==2 else ""
    st.markdown(f"""
    <div style="background:{bg};border:2px solid {color};border-radius:20px;
    padding:26px;text-align:center;margin:14px 0;{anim}">
      <div style="font-size:28px;font-weight:800;color:{color};margin-bottom:6px">{label}</div>
      <div style="font-size:13px;color:#94a3b8;margin-top:6px">{msg}</div>
    </div>""", unsafe_allow_html=True)

def animated_gauge(prob, label, threshold):
    pct  = int(prob*100)
    deg  = int(prob*180)
    color,zone = [("#22c55e","LOW"),("#f59e0b","MEDIUM"),("#ef4444","HIGH")][risk_level(prob, threshold)]
    low_deg, high_deg = int(threshold*180), int(HIGH_RISK*180)
    st.markdown(f"""
    <div style="display:flex;flex-direction:column;align-items:center;padding:12px 0">
      <div style="font-size:12px;color:#64748b;margin-bottom:6px;font-weight:600">{label}</div>
      <div style="position:relative;width:180px;height:92px;overflow:hidden">
        <div style="position:absolute;width:180px;height:180px;border-radius:50%;
          background:conic-gradient(#22c55e 0deg {low_deg}deg,#f59e0b {low_deg}deg {high_deg}deg,
          #ef4444 {high_deg}deg 180deg,#1e3a5f 180deg 360deg)"></div>
        <div style="position:absolute;top:18px;left:18px;width:144px;height:144px;
          border-radius:50%;background:#0a0e1a"></div>
        <div style="position:absolute;bottom:0;left:89px;width:3px;height:82px;
          background:{color};border-radius:3px;transform-origin:bottom center;
          transform:rotate({deg-90}deg)"></div>
        <div style="position:absolute;bottom:-3px;left:83px;width:14px;height:14px;
          border-radius:50%;background:{color}"></div>
      </div>
      <div style="font-size:28px;font-weight:800;color:{color};margin-top:4px">{pct}%</div>
      <div style="font-size:11px;color:{color};font-weight:600;letter-spacing:1px">{zone} RISK</div>
    </div>""", unsafe_allow_html=True)

def validate(label, val, lo, hi):
    if val<lo or val>hi:
        st.warning(f"⚠️ {label} = {val} is outside the normal range ({lo}–{hi}). Please verify.")

def ranges_panel(params):
    with st.expander("📋 Normal Clinical Ranges Reference"):
        for p in params:
            if p in RANGES:
                unit, normal, note = RANGES[p]
                st.markdown(f"""
                <div style="background:#0d1f35;border-left:3px solid #1d4ed8;
                padding:7px 12px;margin:3px 0;border-radius:0 8px 8px 0">
                <span style="color:#38bdf8;font-weight:600">{p}</span>
                <span style="color:#64748b;font-size:11px"> ({unit})</span>
                <span style="color:#94a3b8;font-size:12px"> — Normal: {normal}</span>
                <span style="color:#475569;font-size:11px"> | {note}</span>
                </div>""", unsafe_allow_html=True)

def what_does_it_mean(disease, pred, prob, top_feats):
    status = "detected" if pred==1 else "not detected"
    with st.expander("💡 What does this result mean?", expanded=True):
        badges = "".join([
            f'<span style="background:#1e3a5f;padding:3px 9px;border-radius:6px;'
            f'margin:3px;display:inline-block;color:#38bdf8;font-size:12px">{f}</span>'
            for f in top_feats[:5]
        ])
        st.markdown(f"""
        <div style="background:#0d1f35;border:1px solid #1e3a5f;border-radius:12px;padding:14px">
          <div style="font-size:14px;font-weight:700;color:#f1f5f9;margin-bottom:8px">Plain-English Explanation</div>
          <div style="font-size:13px;color:#94a3b8;line-height:1.8">
            The model predicts <strong style="color:#38bdf8">{disease} {status}</strong>
            with a probability of <strong style="color:#38bdf8">{prob:.1%}</strong>.<br><br>
            <strong style="color:#f1f5f9">Top contributing factors:</strong><br>{badges}<br><br>
            <strong style="color:#ef4444">⚠️ Disclaimer:</strong>
            <span style="color:#64748b"> Educational screening tool only.
            Always consult a qualified medical professional.</span>
          </div>
        </div>""", unsafe_allow_html=True)

def add_history(disease, params, pred, prob, risk):
    entry = {
        "Time":       datetime.now().strftime("%H:%M:%S"),
        "Disease":    disease,
        "Result":     "⚠️ Positive" if pred==1 else "✅ Negative",
        "Probability":f"{prob:.1%}",
        "Risk Level": ["Low","Medium","High"][risk],
    }
    entry.update({k:str(v) for k,v in list(params.items())[:3]})
    st.session_state["history"].insert(0, entry)
    if len(st.session_state["history"])>20:
        st.session_state["history"] = st.session_state["history"][:20]

def show_history():
    if st.session_state["history"]:
        st.markdown("### 📋 Session Prediction History")
        st.dataframe(pd.DataFrame(st.session_state["history"]),
                     use_container_width=True, hide_index=True)
        if st.button("🗑️ Clear History", key="clr_hist"):
            st.session_state["history"] = []
            st.rerun()

def make_pdf(disease, params, pred, prob, risk, top_feats):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors as rc
        from reportlab.pdfgen import canvas as canv
        buf = io.BytesIO()
        c = canv.Canvas(buf, pagesize=A4)
        W, H = A4
        # header
        c.setFillColor(rc.HexColor("#0B2A5C"))
        c.rect(0, H-58, W, 58, fill=1, stroke=0)
        c.setFillColor(rc.white)
        c.setFont("Helvetica-Bold", 18)
        c.drawString(18, H-34, "Smart Healthcare – Patient Risk Report")
        c.setFont("Helvetica", 10)
        c.drawString(18, H-50, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}   |   Disease: {disease}")
        # risk banner
        risk_hex = ["#1E8449","#D4AC0D","#C0392B"][risk]
        c.setFillColor(rc.HexColor(risk_hex))
        c.roundRect(18, H-118, W-36, 46, 8, fill=1, stroke=0)
        c.setFillColor(rc.white)
        c.setFont("Helvetica-Bold", 16)
        c.drawString(26, H-88, f"Risk Level: {['Low','Medium','High'][risk]}   |   Probability: {prob:.1%}")
        c.setFont("Helvetica", 10)
        c.drawString(26, H-106, RISK_CFG[risk][3])
        # params
        c.setFillColor(rc.HexColor("#1C1C1C"))
        c.setFont("Helvetica-Bold", 12)
        c.drawString(18, H-146, "Patient Parameters")
        c.setLineWidth(0.4)
        c.setStrokeColor(rc.HexColor("#CCCCCC"))
        c.line(18, H-150, W-18, H-150)
        y = H-168
        for i,(k,v) in enumerate(params.items()):
            c.setFillColor(rc.HexColor("#F8F9FA") if i%2==0 else rc.white)
            c.rect(18, y-4, W-36, 18, fill=1, stroke=0)
            c.setFillColor(rc.HexColor("#1A5276"))
            c.setFont("Helvetica-Bold", 10)
            c.drawString(22, y+2, str(k))
            c.setFillColor(rc.HexColor("#1C1C1C"))
            c.setFont("Helvetica", 10)
            c.drawString(230, y+2, str(v))
            y -= 20
            if y < 100: break
        # top features
        y -= 8
        c.setFillColor(rc.HexColor("#1C1C1C"))
        c.setFont("Helvetica-Bold", 12)
        c.drawString(18, y, "Top Risk Factors (SHAP)")
        y -= 16
        c.setFont("Helvetica", 10)
        for f in top_feats[:6]:
            c.drawString(28, y, f"• {f}"); y -= 14
        # footer
        c.setFillColor(rc.HexColor("#64748B"))
        c.setFont("Helvetica-Oblique", 8)
        c.drawString(18, 24, "For educational purposes only. Not a clinical diagnostic tool. Consult a qualified physician.")
        c.save()
        buf.seek(0)
        return buf.read()
    except Exception:
        return None

# ═══════════════════════════════════════════════════════════════
#  CACHED PLOT FUNCTIONS
# ═══════════════════════════════════════════════════════════════
@st.cache_resource
def fig_cm(cm_list, labels, title="Confusion Matrix"):
    cm = np.array(cm_list)
    fig, ax = plt.subplots(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels,
                linewidths=1, linecolor="#1e3050",
                annot_kws={"size":14,"weight":"bold"}, ax=ax)
    for txt in ax.texts:
        try: txt.set_color("white" if float(txt.get_text())>cm.max()*.5 else "#94a3b8")
        except ValueError: pass
    ax.set_xlabel("Predicted",fontsize=11); ax.set_ylabel("Actual",fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold", color="#e2e8f0")
    plt.tight_layout(); return fig

@st.cache_resource
def fig_roc(fpr, tpr, auc, disease):
    fig, ax = plt.subplots(figsize=(5,4))
    ax.plot(fpr, tpr, color="#3b82f6", linewidth=2.5, label=f"AUC = {auc:.4f}")
    ax.plot([0,1],[0,1], color="#475569", linewidth=1.5, linestyle="--", label="Random")
    ax.fill_between(fpr, tpr, alpha=.1, color="#3b82f6")
    ax.set_xlabel("False Positive Rate",fontsize=11); ax.set_ylabel("True Positive Rate",fontsize=11)
    ax.set_title(f"ROC Curve — {disease}", fontsize=12, fontweight="bold", color="#e2e8f0")
    ax.legend(loc="lower right",fontsize=10,framealpha=.2); ax.grid(True,alpha=.3)
    plt.tight_layout(); return fig

@st.cache_resource
def fig_prc(prec, rec, ap, disease):
    fig, ax = plt.subplots(figsize=(5,4))
    ax.plot(rec, prec, color="#a78bfa", linewidth=2.5, label=f"AP = {ap:.4f}")
    ax.fill_between(rec, prec, alpha=.1, color="#a78bfa")
    ax.set_xlabel("Recall",fontsize=11); ax.set_ylabel("Precision",fontsize=11)
    ax.set_title(f"Precision-Recall — {disease}", fontsize=12, fontweight="bold", color="#e2e8f0")
    ax.legend(loc="upper right",fontsize=10,framealpha=.2); ax.grid(True,alpha=.3)
    plt.tight_layout(); return fig

@st.cache_resource
def fig_shap(shap_dict, title, top_n=12):
    s = pd.Series(shap_dict).nlargest(top_n)
    fig, ax = plt.subplots(figsize=(10,5))
    colors = ["#ef4444" if v>s.mean() else "#3b82f6" for v in s.values]
    ax.barh(s.index, s.values, color=colors, height=.65)
    ax.set_xlabel("Mean |SHAP value|  (impact on model output)", fontsize=11)
    ax.set_title(f"SHAP Feature Importance — {title}", fontsize=12, fontweight="bold", color="#e2e8f0")
    ax.grid(axis="x",alpha=.3); plt.tight_layout(); return fig

@st.cache_resource
def fig_compare(comp_dict, title):
    names = list(comp_dict.keys())
    aucs  = [comp_dict[n]["auc"] for n in names]
    accs  = [comp_dict[n]["acc"] for n in names]
    recs  = [comp_dict[n]["rec"] for n in names]
    f1s   = [comp_dict[n]["f1"]  for n in names]
    fig, axes = plt.subplots(1, 4, figsize=(18,4))
    colors = ["#3b82f6","#8b5cf6","#06b6d4","#f59e0b"]
    for ax, (vals, lbl) in zip(axes, [(aucs,"ROC-AUC"),(accs,"Accuracy (%)"),(recs,"Recall"),(f1s,"F1-Score")]):
        bars = ax.barh(names, vals, color=colors, height=.5)
        ax.set_title(lbl, color="#e2e8f0", fontsize=12, fontweight="bold")
        ax.set_xlim(0, max(vals)*1.18)
        for bar, v in zip(bars, vals):
            ax.text(v+.003, bar.get_y()+bar.get_height()/2, f"{v:.3f}",
                    va="center", fontsize=9, color="#94a3b8")
        ax.grid(axis="x", alpha=.3)
    fig.suptitle(f"Model Comparison — {title}", color="#f1f5f9", fontsize=13, fontweight="bold")
    plt.tight_layout(); return fig

@st.cache_resource
def fig_dist(csv_path, col, target, l0, l1, disease):
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(6,3.5))
    ax.hist(df[df[target]==0][col].dropna(), bins=28, alpha=.65, color="#22c55e", label=l0, edgecolor="none")
    ax.hist(df[df[target]==1][col].dropna(), bins=28, alpha=.65, color="#ef4444", label=l1, edgecolor="none")
    ax.set_xlabel(col,fontsize=11); ax.set_ylabel("Count",fontsize=11)
    ax.set_title(f"{col} by {disease}", fontsize=12, fontweight="bold", color="#e2e8f0")
    ax.legend(fontsize=10,framealpha=.2); ax.grid(alpha=.3)
    plt.tight_layout(); return fig

def shap_waterfall(model, input_sc, feat_names, title):
    try:
        import shap
        import numpy as np
        np.bool = bool
        base = shap_base(model)
        exp  = shap.TreeExplainer(base)
        sv   = exp.shap_values(input_sc)
        sv1  = positive_class(sv)[0]
        idx  = np.argsort(np.abs(sv1))[-10:]
        svt  = [sv1[i] for i in idx]; fnt=[feat_names[i] for i in idx]
        fig, ax = plt.subplots(figsize=(10,5))
        ax.barh(fnt, svt, color=["#ef4444" if v>0 else "#22c55e" for v in svt], height=.6)
        ax.axvline(0, color="#475569", linewidth=1.5)
        ax.set_xlabel("SHAP value  (positive → raises risk,  negative → lowers risk)", fontsize=10)
        ax.set_title(f"Patient-Level Explanation — {title}", fontsize=12, fontweight="bold", color="#e2e8f0")
        ax.grid(axis="x",alpha=.3); plt.tight_layout()
        return fig, True
    except Exception:
        return None, False

# ═══════════════════════════════════════════════════════════════
#  LOAD MODELS  (run at startup)
# ═══════════════════════════════════════════════════════════════
D_data, H_data, S_data, ok = load_models()
if ok is not True:
    st.error(f"❌ Could not load model files: {ok}\n\n"
             "Make sure ALL .pkl files are in the SAME folder as streamlit_app.py")
    st.stop()

d_model, d_sc, d_feat, d_m, d_comp = D_data
h_model, h_sc, h_enc, h_feat, h_m, h_comp = H_data
s_model, s_sc, s_enc, s_feat, s_m, s_comp = S_data

# ═══════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:18px 0 10px 0">
      <div style="font-size:42px">🏥</div>
      <div style="font-size:19px;font-weight:800;color:#f1f5f9;margin-top:5px">Smart Healthcare – Enhancing Early Disease Detection for Better Healthcare</div>
      <div style="font-size:10px;color:#3b82f6;font-weight:600;margin-top:4px;letter-spacing:1px">MULTI-DISEASE PREDICTION</div>
    </div>
    <hr style="border-color:#1e3050;margin:8px 0">
    """, unsafe_allow_html=True)

    page = st.selectbox("📂 Select Module", [
        "🏠 Home Dashboard",
        "🩺 Diabetes Prediction",
        "❤️ Heart Disease Prediction",
        "🧠 Stroke Prediction",
    ])

    # Quick screen
    st.markdown("<hr style='border-color:#1e3050;margin:10px 0'>", unsafe_allow_html=True)
    st.markdown('<div style="font-size:10px;font-weight:600;color:#64748b;margin-bottom:6px">⚡ QUICK DIABETES SCREEN</div>',
                unsafe_allow_html=True)
    q_g = st.number_input("Glucose",40,400,110,key="qg")
    q_b = st.number_input("BMI",10.0,70.0,27.0,step=0.1,key="qb")
    q_a = st.number_input("Age",1,120,35,key="qa")
    if st.button("⚡ Screen",key="qs"):
        if q_g>=126 or (q_b>=30 and q_a>=45):
            st.error("🚨 High risk — open Diabetes module")
        elif q_g>=100 or q_b>=25:
            st.warning("⚠️ Moderate risk — open Diabetes module")
        else:
            st.success("✅ Low risk indicators")

# ═══════════════════════════════════════════════════════════════
#  HOME DASHBOARD
# ═══════════════════════════════════════════════════════════════
if page == "🏠 Home Dashboard":
    st.markdown("""
    <div style="background:linear-gradient(135deg,#0d1f35,#0a1628);border:1px solid #1e3a5f;
    border-radius:24px;padding:40px 32px;margin-bottom:24px">
      <div style="font-size:36px;font-weight:700;color:#f1f5f9;line-height:1.2;margin-bottom:12px">
        Multi-Disease Prediction System<br>
        <span style="background:linear-gradient(90deg,#3b82f6,#8b5cf6);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent">using Machine Learning</span>
      </div>
      <div style="font-size:14px;color:#64748b;max-width:600px;line-height:1.8">
        Voting Ensemble and Random Forest · SMOTE · SHAP Explainability ·
        Clinical override rules · PDF Report Export
      </div>
    </div>
    """, unsafe_allow_html=True)

    c1,c2,c3,c4 = st.columns(4)
    with c1: card("Total Patients","6,180","#38bdf8","👥")
    with c2: card("Diseases","3","#22c55e","🦠")
    with c3: card("Models","Ensemble + RF","#a78bfa","🤖")
    with c4: card("Explainability","Real SHAP","#f59e0b","🔍")

    st.markdown("<br>", unsafe_allow_html=True)
    section_hdr("Live Model Performance","Pre-trained models — held-out test set","🏆")
    perf = pd.DataFrame({
        "Disease":   ["Diabetes","Heart Disease","Stroke"],
        "Model":     ["Voting(RF+XGB+GB)","Random Forest + SMOTE","Random Forest + SMOTE"],
        "Accuracy":  [f"{d_m['test_acc']:.1f}%", f"{h_m['test_acc']:.1f}%", f"{s_m['test_acc']:.1f}%"],
        "ROC-AUC":   [f"{d_m['auc']:.4f}", f"{h_m['auc']:.4f}", f"{s_m['auc']:.4f}"],
        "CV-AUC":    [f"{d_m['cv_auc']:.4f}", f"{h_m['cv_auc']:.4f}", f"{s_m['cv_auc']:.4f}"],
        "F1":        [f"{d_m['f1']:.4f}", f"{h_m['f1']:.4f}", f"{s_m['f1']:.4f}"],
        "Recall":    [f"{d_m['recall']:.2%}", f"{h_m['recall']:.2%}", f"{s_m['recall']:.2%}"],
        "Threshold": [str(d_m["threshold"]), str(h_m["threshold"]), str(s_m["threshold"])],
    })
    st.dataframe(perf, use_container_width=True, hide_index=True)
    st.markdown("<br>", unsafe_allow_html=True)
    r1,r2,r3 = st.columns(3)
    fpr_d,tpr_d = d_m["roc"]; fpr_h,tpr_h = h_m["roc"]; fpr_s,tpr_s = s_m["roc"]
    with r1: st.pyplot(fig_roc(fpr_d,tpr_d,d_m["auc"],"Diabetes"))
    with r2: st.pyplot(fig_roc(fpr_h,tpr_h,h_m["auc"],"Heart Disease"))
    with r3: st.pyplot(fig_roc(fpr_s,tpr_s,s_m["auc"],"Stroke"))

# ═══════════════════════════════════════════════════════════════
#  DIABETES PAGE
# ═══════════════════════════════════════════════════════════════
elif page == "🩺 Diabetes Prediction":
    section_hdr("Diabetes Prediction","PIMA Indians Dataset — NIDDK/UCI | Voting Ensemble (RF+XGB+GB)","🩺")
    df_d = load_diabetes()

    t1,t2,t3,t4,t5,t6 = st.tabs([
        "📊 Data Analysis","🤖 Model Metrics","🔁 Model Comparison",
        "🎯 Risk Bands","🔍 SHAP Explainability","🔮 Predict"])

    with t1:
        c1,c2,c3,c4 = st.columns(4)
        with c1: card("Records","768","#38bdf8","📋")
        with c2: card("Diabetic",f"{df_d['Outcome'].sum()} (34.9%)","#ef4444","⚠️")
        with c3: card("Non-Diabetic",f"{(df_d['Outcome']==0).sum()} (65.1%)","#22c55e","✅")
        with c4: card("Features","8 original + 7 engineered","#a78bfa","🔬")
        st.markdown("<br>", unsafe_allow_html=True)
        st.dataframe(pd.read_csv("diabetes.csv").head(10), use_container_width=True)
        st.markdown("<br>", unsafe_allow_html=True)
        c1,c2 = st.columns(2)
        with c1: st.pyplot(fig_dist("diabetes.csv","Glucose","Outcome","Non-Diabetic","Diabetic","Diabetes"))
        with c2: st.pyplot(fig_dist("diabetes.csv","BMI","Outcome","Non-Diabetic","Diabetic","Diabetes"))

    with t2:
        c1,c2,c3,c4,c5 = st.columns(5)
        with c1: card("Test Accuracy",f"{d_m['test_acc']:.1f}%","#22c55e","🎯")
        with c2: card("ROC-AUC",f"{d_m['auc']:.4f}","#a78bfa","📈")
        with c3: card("CV-AUC",f"{d_m['cv_auc']:.4f}","#f59e0b","🔁")
        with c4: card("F1-Score",f"{d_m['f1']:.4f}","#06b6d4","⚖️")
        with c5: card("Threshold",str(d_m["threshold"]),"#38bdf8","⚕️")
        st.markdown("<br>", unsafe_allow_html=True)
        fpr,tpr = d_m["roc"]; prec,rec = d_m["prc"]
        c1,c2,c3 = st.columns(3)
        with c1: st.pyplot(fig_cm(d_m["cm"],["No Diabetes","Diabetes"]))
        with c2: st.pyplot(fig_roc(fpr,tpr,d_m["auc"],"Diabetes"))
        with c3: st.pyplot(fig_prc(prec,rec,d_m["avg_prec"],"Diabetes"))
        st.markdown("**Classification Report**")
        st.dataframe(pd.DataFrame(d_m["report"]).T.round(3), use_container_width=True)

    with t3:
        st.markdown("### 🔁 Model Comparison — Diabetes")
        st.info("All 4 algorithms on the same test split (models trained on SMOTE-balanced data). Results from pre-computed cache — instant.")
        st.pyplot(fig_compare(d_comp,"Diabetes"))
        cdf = pd.DataFrame(d_comp).T.round(4)
        cdf.columns=["Accuracy (%)","ROC-AUC","F1-Score","Recall"]
        st.dataframe(cdf, use_container_width=True)

    with t4:
        st.info(f"Based on the predicted probability (after clinical overrides) — Low: below {d_m['threshold']:.0%} | Medium: {d_m['threshold']:.0%} to {HIGH_RISK:.0%} | High: {HIGH_RISK:.0%} or more")

    with t5:
        st.markdown("### 🔍 SHAP Feature Importance — Diabetes (Random Forest member of the ensemble)")
        st.info("Pre-computed SHAP values — instant display. Red bars = above-average impact.")
        st.pyplot(fig_shap(d_m['shap_importance'],"Diabetes"))

    with t6:
        st.markdown("### 👤 Enter Patient Details")
        # BMI Calculator
        st.markdown("##### 🔢 BMI Calculator")
        bh,bw,bc = st.columns(3)
        with bh: hcm = st.number_input("Height (cm)",100,220,165,key="d_hcm")
        with bw: wkg = st.number_input("Weight (kg)",30,200,70,key="d_wkg")
        with bc: st.metric("Calculated BMI",f"{wkg/((hcm/100)**2):.1f}")
        auto_bmi = round(wkg/((hcm/100)**2),1)
        st.markdown("---")
        ranges_panel(["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"])
        c1,c2 = st.columns(2)
        with c1:
            preg = st.number_input("🤱 Pregnancies",0,20,1)
            gluc = st.number_input("🩸 Glucose (mg/dL)",40.0,400.0,110.0)
            bp   = st.number_input("💓 Blood Pressure (mmHg)",30.0,150.0,72.0)
            skin = st.number_input("📏 Skin Thickness (mm)",1.0,100.0,29.0)
        with c2:
            ins  = st.number_input("💉 Insulin (µU/mL)",0.0,900.0,125.0)
            bmi  = st.number_input("⚖️ BMI",10.0,70.0,float(auto_bmi),step=0.1)
            dpf  = st.number_input("🧬 Diabetes Pedigree Function",0.0,3.0,0.3,step=0.01)
            age  = st.number_input("🎂 Age",1,120,35)
        validate("Glucose",gluc,40,400); validate("BMI",bmi,10,60)

        if st.button("🔮 Predict Diabetes Risk", key="d_pred"):
            row = [preg,gluc,bp,skin,ins,bmi,dpf,age,
                   gluc*bmi/100, age*dpf, ins/(gluc+1), bp*bmi/100,
                   gluc**2/10000, bmi**2/1000, age*bmi/1000]
            arr = np.array([row])
            isc = d_sc.transform(arr)
            raw = d_model.predict_proba(isc)[0][1]
            pred, prob = override_d(gluc,bmi,age,dpf,raw)
            pm = risk_level(prob, d_m['threshold'])
            top_f = sorted(d_m['shap_importance'], key=d_m['shap_importance'].get, reverse=True)[:5]
            st.markdown("---")
            c1,c2 = st.columns(2)
            with c1:
                st.markdown("**Binary Prediction**")
                if pred==1: st.error(f"⚠️ Diabetes Risk Detected — {prob:.1%}")
                else:       st.success(f"✅ No Diabetes Detected — {prob:.1%}")
                animated_gauge(prob,"Diabetes Probability",d_m["threshold"])
            with c2:
                st.markdown("**Risk Level**")
                risk_badge(int(pm))
            what_does_it_mean("Diabetes",pred,prob,top_f)
            fw,okw = shap_waterfall(d_model,isc,d_feat,"Diabetes")
            if okw: st.markdown("**🔍 SHAP Patient Explanation**"); st.pyplot(fw)
            params = {"Glucose":gluc,"BMI":bmi,"Age":age,"Pregnancies":preg,"Insulin":ins}
            add_history("Diabetes",params,pred,prob,int(pm))
            pdf = make_pdf("Diabetes",params,pred,prob,int(pm),top_f)
            if pdf:
                st.download_button("📄 Download PDF Report",pdf,
                    f"report_diabetes_{datetime.now().strftime('%H%M%S')}.pdf","application/pdf")
        show_history()

# ═══════════════════════════════════════════════════════════════
#  HEART DISEASE PAGE
# ═══════════════════════════════════════════════════════════════
elif page == "❤️ Heart Disease Prediction":
    section_hdr("Heart Disease Prediction","Cleveland Clinic Foundation — UCI ML Repository | Random Forest + SMOTE","❤️")
    df_h = load_heart()

    t1,t2,t3,t4,t5,t6 = st.tabs([
        "📊 Data Analysis","🤖 Model Metrics","🔁 Model Comparison",
        "🎯 Risk Bands","🔍 SHAP Explainability","🔮 Predict"])

    with t1:
        c1,c2,c3,c4 = st.columns(4)
        with c1: card("Records",str(len(df_h)),"#38bdf8","📋")
        with c2: card("Heart Disease",f"{df_h['target'].sum()} ({df_h['target'].mean():.0%})","#ef4444","❤️")
        with c3: card("Healthy",str((df_h["target"]==0).sum()),"#22c55e","✅")
        with c4: card("Features","13 original + 5 engineered","#a78bfa","🔬")
        st.markdown("<br>", unsafe_allow_html=True)
        st.dataframe(pd.read_csv("heart__1_.csv").head(10), use_container_width=True)
        st.markdown("<br>", unsafe_allow_html=True)
        c1,c2 = st.columns(2)
        with c1: st.pyplot(fig_dist("heart__1_.csv","age","target","No Disease","Heart Disease","Heart"))
        with c2: st.pyplot(fig_dist("heart__1_.csv","thalach","target","No Disease","Heart Disease","Heart"))

    with t2:
        c1,c2,c3,c4,c5 = st.columns(5)
        with c1: card("Test Accuracy",f"{h_m['test_acc']:.1f}%","#22c55e","🎯")
        with c2: card("ROC-AUC",f"{h_m['auc']:.4f}","#a78bfa","📈")
        with c3: card("CV-AUC",f"{h_m['cv_auc']:.4f}","#f59e0b","🔁")
        with c4: card("F1-Score",f"{h_m['f1']:.4f}","#06b6d4","⚖️")
        with c5: card("Threshold",str(h_m["threshold"]),"#38bdf8","⚕️")
        fpr,tpr = h_m["roc"]; prec,rec = h_m["prc"]
        c1,c2,c3 = st.columns(3)
        with c1: st.pyplot(fig_cm(h_m["cm"],["No Disease","Heart Disease"]))
        with c2: st.pyplot(fig_roc(fpr,tpr,h_m["auc"],"Heart Disease"))
        with c3: st.pyplot(fig_prc(prec,rec,h_m["avg_prec"],"Heart Disease"))
        st.dataframe(pd.DataFrame(h_m["report"]).T.round(3), use_container_width=True)

    with t3:
        st.info("All 4 algorithms on the same test split (models trained on SMOTE-balanced data). Loaded from pre-computed cache.")
        st.pyplot(fig_compare(h_comp,"Heart Disease"))
        cdf = pd.DataFrame(h_comp).T.round(4)
        cdf.columns=["Accuracy (%)","ROC-AUC","F1-Score","Recall"]
        st.dataframe(cdf, use_container_width=True)

    with t4:
        st.info(f"Based on the predicted probability (after clinical overrides) — Low: below {h_m['threshold']:.0%} | Medium: {h_m['threshold']:.0%} to {HIGH_RISK:.0%} | High: {HIGH_RISK:.0%} or more")

    with t5:
        st.info("Pre-computed SHAP values. Red = above-average impact.")
        st.pyplot(fig_shap(h_m['shap_importance'],"Heart Disease"))

    with t6:
        st.markdown("### 👤 Enter Patient Details")
        ranges_panel(["trestbps","chol","thalach","oldpeak"])
        c1,c2 = st.columns(2)
        with c1:
            age_i    = st.number_input("🎂 Age",20,100,50)
            sex_i    = st.selectbox("👤 Sex",[0,1],format_func=lambda x:"Female" if x==0 else "Male")
            cp_i     = st.selectbox("💔 Chest Pain (0=typical, 1=atypical, 2=non-anginal, 3=asymptomatic)",[0,1,2,3])
            trest_i  = st.number_input("💓 Resting BP (mmHg)",60,220,120)
            chol_i   = st.number_input("🧪 Cholesterol (mg/dL)",100,600,200)
            fbs_i    = st.selectbox("🍬 Fasting Sugar >120 mg/dL?",[0,1],format_func=lambda x:"Yes" if x==1 else "No")
            restecg_i= st.selectbox("📟 Resting ECG (0=normal, 1=ST-T wave, 2=LV hypertrophy)",[0,1,2])
        with c2:
            thalach_i= st.number_input("💗 Max Heart Rate",40,220,150)
            exang_i  = st.selectbox("🏃 Exercise-Induced Angina?",[0,1],format_func=lambda x:"Yes" if x==1 else "No")
            oldpeak_i= st.number_input("📉 ST Depression (Oldpeak)",0.0,7.0,1.0,step=0.1)
            slope_i  = st.selectbox("📐 ST Slope (0=upsloping, 1=flat, 2=downsloping)",[0,1,2])
            ca_i     = st.selectbox("🔬 Major Vessels Blocked (0–4)",[0,1,2,3,4])
            thal_i   = st.selectbox("🩺 Thalassemia (0=normal, 1=fixed defect, 2=reversible defect)",[0,1,2])
        validate("Resting BP",trest_i,60,200); validate("Cholesterol",chol_i,100,564)

        if st.button("🔮 Predict Heart Disease Risk", key="h_pred"):
            rv = [age_i,
                  h_enc["sex"].transform([str(sex_i)])[0],
                  h_enc["cp"].transform([str(cp_i)])[0],
                  trest_i, chol_i,
                  h_enc["fbs"].transform([str(fbs_i)])[0],
                  h_enc["restecg"].transform([str(restecg_i)])[0],
                  thalach_i,
                  h_enc["exang"].transform([str(exang_i)])[0],
                  oldpeak_i,
                  h_enc["slope"].transform([str(slope_i)])[0],
                  ca_i,
                  h_enc["thal"].transform([str(thal_i)])[0],
                  age_i*thalach_i/1000, chol_i*age_i/1000,
                  trest_i/120+chol_i/200, oldpeak_i*age_i/100, thalach_i/(age_i+1)]
            arr = np.array([rv])
            isc = h_sc.transform(arr)
            raw = h_model.predict_proba(isc)[0][1]
            pred, prob = override_h(trest_i,chol_i,ca_i,exang_i,raw)
            pm = risk_level(prob, h_m['threshold'])
            top_f = sorted(h_m['shap_importance'], key=h_m['shap_importance'].get, reverse=True)[:5]
            st.markdown("---")
            c1,c2 = st.columns(2)
            with c1:
                if pred==1: st.error(f"⚠️ Heart Disease Risk Detected — {prob:.1%}")
                else:       st.success(f"✅ No Heart Disease Detected — {prob:.1%}")
                animated_gauge(prob,"Heart Disease Probability",h_m["threshold"])
            with c2:
                risk_badge(int(pm))
            what_does_it_mean("Heart Disease",pred,prob,top_f)
            fw,okw = shap_waterfall(h_model,isc,h_feat,"Heart Disease")
            if okw: st.pyplot(fw)
            params = {"Age":age_i,"BP":trest_i,"Chol":chol_i,"MaxHR":thalach_i,"Vessels":ca_i}
            add_history("Heart Disease",params,pred,prob,int(pm))
            pdf = make_pdf("Heart Disease",params,pred,prob,int(pm),top_f)
            if pdf:
                st.download_button("📄 Download PDF Report",pdf,
                    f"report_heart_{datetime.now().strftime('%H%M%S')}.pdf","application/pdf")
        show_history()

# ═══════════════════════════════════════════════════════════════
#  STROKE PAGE
# ═══════════════════════════════════════════════════════════════
elif page == "🧠 Stroke Prediction":
    section_hdr("Stroke Prediction","Kaggle Stroke Prediction Dataset — 5,110 patients | Random Forest + SMOTE","🧠")
    df_s = load_stroke()

    t1,t2,t3,t4,t5,t6 = st.tabs([
        "📊 Data Analysis","🤖 Model Metrics","🔁 Model Comparison",
        "🎯 Risk Bands","🔍 SHAP Explainability","🔮 Predict"])

    with t1:
        c1,c2,c3,c4 = st.columns(4)
        with c1: card("Records","5,110","#38bdf8","📋")
        with c2: card("Stroke Cases","249 (4.9%)","#ef4444","⚠️")
        with c3: card("No Stroke","4,861","#22c55e","✅")
        with c4: card("After SMOTE","Balanced 50/50","#a78bfa","⚖️")
        st.info("4.9% stroke cases — severe class imbalance corrected with real SMOTE (k-NN based). Threshold lowered to 0.30 for medical safety.")
        st.dataframe(pd.read_csv("healthcare-dataset-stroke-data.csv").head(10), use_container_width=True)
        c1,c2 = st.columns(2)
        with c1: st.pyplot(fig_dist("healthcare-dataset-stroke-data.csv","age","stroke","No Stroke","Stroke","Stroke"))
        with c2: st.pyplot(fig_dist("healthcare-dataset-stroke-data.csv","avg_glucose_level","stroke","No Stroke","Stroke","Stroke"))

    with t2:
        c1,c2,c3,c4,c5 = st.columns(5)
        with c1: card("Test Accuracy",f"{s_m['test_acc']:.1f}%","#22c55e","🎯")
        with c2: card("ROC-AUC",f"{s_m['auc']:.4f}","#a78bfa","📈")
        with c3: card("CV-AUC",f"{s_m['cv_auc']:.4f}","#f59e0b","🔁")
        with c4: card("F1-Score",f"{s_m['f1']:.4f}","#06b6d4","⚖️")
        with c5: card("Threshold","0.30 (conservative)","#38bdf8","⚕️")
        st.warning("For stroke (4.9% positive class), ROC-AUC is the meaningful metric. A model predicting 'No Stroke' always gets 95% accuracy but 0.5 AUC — useless. Our model achieves meaningful AUC on this dataset.")
        fpr,tpr = s_m["roc"]; prec,rec = s_m["prc"]
        c1,c2,c3 = st.columns(3)
        with c1: st.pyplot(fig_cm(s_m["cm"],["No Stroke","Stroke"]))
        with c2: st.pyplot(fig_roc(fpr,tpr,s_m["auc"],"Stroke"))
        with c3: st.pyplot(fig_prc(prec,rec,s_m["avg_prec"],"Stroke"))
        st.dataframe(pd.DataFrame(s_m["report"]).T.round(3), use_container_width=True)

    with t3:
        st.info("All 4 algorithms on the same test split (models trained on SMOTE-balanced data). Loaded from pre-computed cache.")
        st.pyplot(fig_compare(s_comp,"Stroke"))
        cdf = pd.DataFrame(s_comp).T.round(4)
        cdf.columns=["Accuracy (%)","ROC-AUC","F1-Score","Recall"]
        st.dataframe(cdf, use_container_width=True)

    with t4:
        st.info(f"Based on the predicted probability (after clinical overrides) — Low: below {s_m['threshold']:.0%} | Medium: {s_m['threshold']:.0%} to {HIGH_RISK:.0%} | High: {HIGH_RISK:.0%} or more")

    with t5:
        st.info("Pre-computed SHAP values. Age and avg_glucose_level typically dominate for stroke.")
        st.pyplot(fig_shap(s_m['shap_importance'],"Stroke"))

    with t6:
        st.markdown("### 👤 Enter Patient Details")
        ranges_panel(["avg_glucose_level","bmi","Age"])
        c1,c2 = st.columns(2)
        with c1:
            gen_i  = st.selectbox("👤 Gender",["Male","Female"])
            age_i  = st.number_input("🎂 Age",0,120,45)
            hyp_i  = st.selectbox("💊 Hypertension",[0,1],format_func=lambda x:"Yes" if x else "No")
            hd_i   = st.selectbox("❤️ Heart Disease",[0,1],format_func=lambda x:"Yes" if x else "No")
            mar_i  = st.selectbox("💍 Ever Married",["Yes","No"])
        with c2:
            work_i = st.selectbox("💼 Work Type",["Private","Self-employed","Govt_job","children","Never_worked"])
            res_i  = st.selectbox("🏠 Residence",["Urban","Rural"])
            gluc_i = st.number_input("🩸 Avg Glucose (mg/dL)",40.0,400.0,100.0)
            bmi_i  = st.number_input("⚖️ BMI",10.0,70.0,26.0,step=0.1)
            smoke_i= st.selectbox("🚬 Smoking Status",["never smoked","formerly smoked","smokes","Unknown"])
        validate("Avg Glucose",gluc_i,40,400); validate("BMI",bmi_i,10,60)

        if st.button("🔮 Predict Stroke Risk", key="s_pred"):
            row = {
                "gender":           s_enc["gender"].transform([gen_i])[0],
                "age":              age_i,
                "hypertension":     hyp_i,
                "heart_disease":    hd_i,
                "ever_married":     s_enc["ever_married"].transform([mar_i])[0],
                "work_type":        s_enc["work_type"].transform([work_i])[0],
                "Residence_type":   s_enc["Residence_type"].transform([res_i])[0],
                "avg_glucose_level":gluc_i,
                "bmi":              bmi_i,
                "smoking_status":   s_enc["smoking_status"].transform([smoke_i])[0],
                "age_glucose":      age_i*gluc_i/1000,
                "bmi_age":          bmi_i*age_i/100,
                "glucose_bmi":      gluc_i*bmi_i/100,
                "age_hypert":       age_i*hyp_i,
                "age_hd":           age_i*hd_i,
                "age_sq":           age_i**2/1000,
                "hypert_hd":        hyp_i*hd_i,
            }
            arr = np.array([[row[f] for f in s_feat]])
            isc = s_sc.transform(arr)
            raw = s_model.predict_proba(isc)[0][1]
            pred, prob = override_s(age_i,gluc_i,hyp_i,hd_i,raw)
            pm = risk_level(prob, s_m['threshold'])
            top_f = sorted(s_m['shap_importance'], key=s_m['shap_importance'].get, reverse=True)[:5]
            st.markdown("---")
            c1,c2 = st.columns(2)
            with c1:
                if pred==1: st.error(f"⚠️ Stroke Risk Detected — {prob:.1%}")
                else:       st.success(f"✅ Low Stroke Risk — {prob:.1%}")
                animated_gauge(prob,"Stroke Probability",s_m["threshold"])
            with c2:
                risk_badge(int(pm))
            what_does_it_mean("Stroke",pred,prob,top_f)
            fw,okw = shap_waterfall(s_model,isc,s_feat,"Stroke")
            if okw: st.pyplot(fw)
            params = {"Age":age_i,"Glucose":gluc_i,"BMI":bmi_i,"Hypertension":hyp_i,"HeartDisease":hd_i}
            add_history("Stroke",params,pred,prob,int(pm))
            pdf = make_pdf("Stroke",params,pred,prob,int(pm),top_f)
            if pdf:
                st.download_button("📄 Download PDF Report",pdf,
                    f"report_stroke_{datetime.now().strftime('%H%M%S')}.pdf","application/pdf")
        show_history()

# ═══════════════════════════════════════════════════════════════
#  FOOTER
# ═══════════════════════════════════════════════════════════════
st.markdown("""
<hr style="border-color:#1e3050;margin-top:36px">
<div style="text-align:center;padding:14px 0;font-size:10px;color:#334155">
  Smart Healthcare – Enhancing Early Disease Detection for Better Healthcare — B.Tech Final Year Project |
  Voting Ensemble and Random Forest · SMOTE · SHAP · Clinical override rules |
  Datasets: UCI ML Repository, Kaggle Healthcare |
  <em>Educational purposes only — not a medical diagnostic tool</em>
</div>
""", unsafe_allow_html=True)
