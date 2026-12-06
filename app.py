import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score

st.set_page_config(
    page_title="Heart Disease | Medical Classification Project",
    page_icon="🫀",
    layout="wide",
)

# ------------------------------------------------------------------ styling
st.markdown(
    """
<style>
.block-container {padding-top: 1.2rem; padding-left:2rem; padding-right:2rem; max-width: 100%;}
header[data-testid="stHeader"] {background: transparent;}
.hero {
    display:flex; align-items:center; gap:22px;
    background: linear-gradient(120deg,#0F5C66 0%,#1B7F8C 100%);
    color:#F2FAFB; padding:20px 28px; border-radius:18px;
    box-shadow:0 4px 14px rgba(15,60,70,.25); margin-bottom:18px;
}
.hero h1 {margin:0; font-size:2rem; color:#F2FAFB; letter-spacing:.3px;}
.hero p {margin:4px 0 0 0; font-size:1rem; opacity:.92;}
.hero .tag {display:inline-block; margin-top:8px; padding:3px 12px;
    background:rgba(255,255,255,.16); border-radius:20px; font-size:.85rem;}
.sec-title {font-size:1.5rem; font-weight:700; color:#0F4C57; margin:4px 0 12px 0;
    border-left:6px solid #C62828; padding-left:12px;}
div[data-testid="stPlotlyChart"] {
    background:#F7FBFC; border-radius:14px; padding:0; overflow:hidden;
    box-shadow:0 2px 8px rgba(15,60,70,.12);
}
section[data-testid="stSidebar"] .stButton > button {
    width:100%; border-radius:14px; padding:1.1rem 1rem; font-size:1.05rem; font-weight:600; margin-bottom:.7rem;
    text-align:left; border:1px solid #9CC3CA;
}
.side-brand {text-align:center; padding:6px 0 0 0; margin-bottom:56px;}
.side-brand svg {filter: drop-shadow(0 4px 8px rgba(15,60,70,.35));}
.side-title {color:#0F4C57; font-weight:800; font-size:1.35rem; margin-top:10px;}
.side-sub {color:#2F6F79; font-size:.9rem; letter-spacing:1.5px; text-transform:uppercase;}
.st-key-nav0 button {background:linear-gradient(135deg,#1976D2,#0D47A1); color:#fff; border:none;}
.st-key-nav1 button {background:linear-gradient(135deg,#00A896,#00695C); color:#fff; border:none;}
.st-key-nav2 button {background:linear-gradient(135deg,#F9A825,#E65100); color:#fff; border:none;}
.st-key-nav3 button {background:linear-gradient(135deg,#E53935,#8E0000); color:#fff; border:none;}
section[data-testid="stSidebar"] .stButton > button p {color:#fff; font-size:1.05rem;}
section[data-testid="stSidebar"] .stButton > button {opacity:.78; transition:all .15s;}
section[data-testid="stSidebar"] .stButton > button:hover {opacity:1; transform:translateY(-2px);}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    opacity:1; box-shadow:0 0 0 3px #F2FAFB, 0 6px 14px rgba(0,0,0,.3);}
div[data-testid="stCode"] pre, div[data-testid="stCode"] code {font-size:1.25rem !important; line-height:1.6;}
table.big {width:100%; border-collapse:collapse; font-size:1.25rem; background:#F7FBFC;
    border-radius:12px; overflow:hidden; box-shadow:0 2px 8px rgba(15,60,70,.12);}
table.big th {background:#0F5C66; color:#fff; padding:14px 16px; text-align:center;}
table.big td {padding:14px 16px; text-align:center; border-bottom:1px solid #D5E6E9;}
table.big tr.best td {background:#BFE6C8; font-weight:800;}
.sub-big {font-size:1.7rem; font-weight:700; color:#0F4C57; margin:18px 0 8px 0;}
.result-card {border-radius:16px; padding:22px 26px; color:white; margin-top:10px;
    box-shadow:0 4px 14px rgba(0,0,0,.18);}
.result-card h2 {margin:0 0 6px 0; color:white;}
.result-card p {margin:0; font-size:1.05rem;}
.note {font-size:.85rem; opacity:.8;}
</style>
""",
    unsafe_allow_html=True,
)

HEART_SVG = """
<svg width="78" height="78" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">
  <path d="M32 56 C10 40 4 27 4 19 C4 11 10 6 17 6 C23 6 28 9 32 15
           C36 9 41 6 47 6 C54 6 60 11 60 19 C60 27 54 40 32 56 Z"
        fill="#E53935" stroke="#FFFFFF" stroke-width="2"/>
  <polyline points="6,32 20,32 25,22 31,42 37,27 41,32 58,32"
            fill="none" stroke="#FFFFFF" stroke-width="3"
            stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""

SIDE_HEART = """
<svg width="120" height="120" viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="hg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#FF6B6B"/><stop offset="1" stop-color="#B71C1C"/>
    </linearGradient>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#14808C"/><stop offset="1" stop-color="#0B4F59"/>
    </linearGradient>
  </defs>
  <circle cx="60" cy="60" r="56" fill="url(#bg)" stroke="#F2FAFB" stroke-width="3"/>
  <circle cx="60" cy="60" r="47" fill="none" stroke="#F2FAFB" stroke-opacity=".35" stroke-width="1.5"/>
  <path d="M60 94 C30 72 22 55 22 44 C22 33 30 26 40 26 C48 26 55 30 60 38
           C65 30 72 26 80 26 C90 26 98 33 98 44 C98 55 90 72 60 94 Z"
        fill="url(#hg)" stroke="#FFFFFF" stroke-width="2.5"/>
  <path d="M34 36 C37 31 42 29 46 30" fill="none" stroke="#FFFFFF" stroke-opacity=".6"
        stroke-width="3" stroke-linecap="round"/>
  <polyline points="26,58 44,58 51,44 60,74 68,52 73,58 94,58" fill="none" stroke="#FFFFFF"
        stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""


def plot(fig, **kw):
    """Make every chart fill its card and stay readable."""
    fig.update_layout(font=dict(size=17), margin=dict(l=60, r=40, t=80, b=60))
    fig.update_traces(number_font_size=84, selector=dict(type="indicator"))
    fig.update_layout(title_font_size=24)
    st.plotly_chart(fig, **kw)


# --------------------------------------------------------------------- data
CSV_NAME = "heart.csv"


@st.cache_data(show_spinner=False)
def load_data(path_or_bytes):
    df = pd.read_csv(path_or_bytes)
    # ---- same cleaning as the notebook
    df["Cholesterol"] = df["Cholesterol"].replace(
        0, df["Cholesterol"].replace(0, np.nan).mean()
    )
    neg = df["Oldpeak"][df["Oldpeak"] < 0].unique()
    df["Oldpeak"] = df["Oldpeak"].replace(neg, df["Oldpeak"][df["Oldpeak"] > 0].mean())
    return df


def get_df():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, CSV_NAME)
    if os.path.exists(path):
        return load_data(path)
    st.warning(f"`{CSV_NAME}` was not found next to app.py. Upload it to continue.")
    up = st.file_uploader("Upload heart.csv", type="csv")
    if up is None:
        st.stop()
    return load_data(up)


@st.cache_resource(show_spinner="Training models...")
def train_models(df):
    x = df.drop(columns="HeartDisease")
    y = df["HeartDisease"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, random_state=42, test_size=0.2, stratify=y
    )
    cat_cols = x.select_dtypes(exclude="number").columns
    num_cols = x.select_dtypes(include="number").columns
    preprocessor = ColumnTransformer(
        [
            ("OneHotEncoder", OneHotEncoder(drop="first"), cat_cols),
            ("StandardScaler", StandardScaler(), num_cols),
        ]
    )
    xtr = preprocessor.fit_transform(x_train)
    xte = preprocessor.transform(x_test)

    models = {
        "Logistic Regression": LogisticRegression(),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "XGB": XGBClassifier(),
    }
    rows, reports = [], {}
    for name, m in models.items():
        m.fit(xtr, y_train)
        pred = m.predict(xte)
        rep = classification_report(y_test, pred, output_dict=True)
        reports[name] = classification_report(y_test, pred)
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": rep["weighted avg"]["precision"],
                "Recall": rep["weighted avg"]["recall"],
                "F1-score": rep["weighted avg"]["f1-score"],
            }
        )
    lg = LogisticRegression()
    lg.fit(xtr, y_train)
    best_report = classification_report(y_test, lg.predict(xte))
    return pd.DataFrame(rows), reports, best_report, lg, preprocessor, list(x.columns)


# ---------------------------------------------------------------- page: EDA
def page_eda(df):
    st.markdown('<div class="sec-title">EDA Dashboard</div>', unsafe_allow_html=True)
    PC = dict(width="stretch", theme=None)

    # ---- row 1: 4 KPIs
    hd_pct = df["HeartDisease"].mean() * 100
    avg_chol = df["Cholesterol"].mean()
    avg_hr = df["MaxHR"].mean()
    gp = (df["Sex"].value_counts(normalize=True) * 100).reset_index()
    gp["Sex"] = gp["Sex"].map({"M": "Male", "F": "Female"})
    gp.columns = ["Gender", "Percent"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        fig = go.Figure(go.Indicator(
            mode="number", value=hd_pct,
            title={"text": "People with heart disease"},
            number={"suffix": "%", "valueformat": ".1f", "font": {"color": "red"}}))
        fig.update_layout(height=340)
        plot(fig, **PC)
    with c2:
        fig = go.Figure(go.Indicator(
            mode="number", value=avg_chol,
            title={"text": "Average cholesterol"}, number={"valueformat": ".1f"}))
        fig.update_layout(height=340)
        plot(fig, **PC)
    with c3:
        fig = go.Figure(go.Indicator(
            mode="number", value=avg_hr,
            title={"text": "Average max heart rate"}, number={"valueformat": ".1f"}))
        fig.update_layout(height=340)
        plot(fig, **PC)
    with c4:
        fig = px.pie(gp, names="Gender", values="Percent", hole=0.4,
                     title="Gender percentage in the data")
        fig.update_layout(height=340)
        plot(fig, **PC)

    # ---- row 2: Q5, Q6, Q7
    age_groups = pd.cut(df["Age"], bins=[0, 35, 45, 55, 65, 100],
                        labels=["Up to 35", "36-45", "46-55", "56-65", "Over 65"])
    arp = (df.groupby(age_groups, observed=True)["HeartDisease"].mean() * 100).reset_index()
    arp.columns = ["Age Range", "Heart Disease %"]

    gr = (df.groupby("Sex")["HeartDisease"].mean() * 100).reset_index()
    gr["Sex"] = gr["Sex"].map({"M": "Male", "F": "Female"})
    gr.columns = ["Gender", "Heart Disease %"]

    fbs = (df.groupby("FastingBS")["HeartDisease"].mean() * 100).reset_index()
    fbs["FastingBS"] = fbs["FastingBS"].map({0: "Normal", 1: "High"})
    fbs.columns = ["Fasting Blood Sugar", "Heart Disease %"]

    cpr = (df.groupby("ChestPainType")["HeartDisease"].mean() * 100
           ).sort_values(ascending=False).reset_index()
    cpr.columns = ["Chest Pain Type", "Heart Disease %"]

    figs = [
        (px.line(arp, x="Age Range", y="Heart Disease %", markers=True,
                 text="Heart Disease %", title="Heart disease rate (%) by age range")
         .update_traces(line_color="red", texttemplate="%{text:.1f}%",
                        textposition="top center")),
        px.bar(gr, x="Heart Disease %", y="Gender", orientation="h",
               color_discrete_sequence=["red"], text_auto=".1f",
               title="Heart disease rate (%) by gender"),
        px.bar(fbs, x="Fasting Blood Sugar", y="Heart Disease %",
               color_discrete_sequence=["red"], text_auto=".1f",
               title="Heart disease rate (%) by fasting blood sugar"),
        px.density_heatmap(df, x="Age", y="MaxHR", nbinsx=15, nbinsy=15,
                           color_continuous_scale="Blues", title="Age vs max heart rate"),
        px.scatter(df, x="Age", y="Cholesterol", marginal_x="histogram",
                   marginal_y="box", title="Age vs cholesterol"),
        px.bar(cpr, x="Chest Pain Type", y="Heart Disease %",
               color="Heart Disease %", color_continuous_scale="reds",
               text_auto=".1f", title="Heart disease rate (%) by chest pain type"),
    ]
    for i in range(0, len(figs), 2):
        c1, c2 = st.columns(2)
        for col, fig in zip((c1, c2), figs[i:i + 2]):
            with col:
                fig.update_layout(height=620)
                plot(fig, **PC)


# ------------------------------------------------------- page: comparison
def page_comparison(df):
    st.markdown('<div class="sec-title">Heart Disease Comparison</div>', unsafe_allow_html=True)
    PC = dict(width="stretch", theme=None)
    status = {0: "Healthy", 1: "Heart Disease"}
    colors = {"Healthy": "green", "Heart Disease": "red"}
    d = df.assign(Status=df["HeartDisease"].map(status))
    H = 620

    aa = d.groupby("Status")["Age"].mean().reset_index()
    cp = d.groupby(["Status", "ChestPainType"]).size().reset_index(name="count")
    ecg = (d.groupby("Status")["RestingECG"].value_counts(normalize=True) * 100
           ).reset_index(name="percent")
    st_ = (d.groupby("Status")["ST_Slope"].value_counts(normalize=True) * 100
           ).reset_index(name="percent")
    cd = pd.get_dummies(df, drop_first=True).corr()["HeartDisease"].drop(
        "HeartDisease").sort_values().reset_index()
    cd.columns = ["Feature", "Correlation"]
    cd["Effect"] = np.where(cd["Correlation"] > 0, "Raises risk", "Lowers risk")

    figs = [
        px.histogram(d, x="Age", color="Status", barmode="overlay", opacity=0.7, nbins=20,
                     color_discrete_map=colors, title="Age distribution by heart disease status"),
        px.bar(aa, x="Age", y="Status", orientation="h", color="Status",
               color_discrete_map=colors, text_auto=".1f",
               title="Average age by heart disease status"),
        px.box(d, x="Status", y="RestingBP", color="Status", color_discrete_map=colors,
               title="Resting blood pressure by heart disease status"),
        px.violin(d, x="Status", y="Cholesterol", color="Status", box=True,
                  color_discrete_map=colors, title="Cholesterol by heart disease status"),
        px.histogram(d, x="MaxHR", color="Status", marginal="violin", barmode="overlay",
                     opacity=0.7, color_discrete_map=colors,
                     title="Max heart rate by heart disease status"),
        px.strip(d, x="Status", y="Oldpeak", color="Status", color_discrete_map=colors,
                 title="Oldpeak by heart disease status"),
        px.bar(cp, x="ChestPainType", y="count", color="Status", barmode="group",
               color_discrete_map=colors, text_auto=True,
               title="Chest pain type by heart disease status"),
        px.bar(ecg, x="percent", y="RestingECG", color="Status", barmode="group",
               orientation="h", color_discrete_map=colors, text_auto=".1f",
               title="Resting ECG result (%) within each group"),
        px.bar(st_, x="ST_Slope", y="percent", color="Status", barmode="group",
               color_discrete_map=colors, text_auto=".1f",
               title="ST slope (%) within each group"),
        px.bar(cd, x="Correlation", y="Feature", orientation="h", color="Effect",
               color_discrete_map={"Raises risk": "red", "Lowers risk": "green"},
               title="Correlation of each feature with heart disease"),
    ]
    for i in range(0, len(figs), 2):
        c1, c2 = st.columns(2)
        for col, fig in zip((c1, c2), figs[i:i + 2]):
            with col:
                fig.update_layout(height=H)
                plot(fig, **PC)


# ------------------------------------------------------------- page: models
def page_models(df):
    st.markdown('<div class="sec-title">Model Results</div>', unsafe_allow_html=True)
    res, reports, best_report, *_ = train_models(df)

    st.markdown('<div class="sub-big">Models comparison (test set)</div>', unsafe_allow_html=True)
    st.caption("Precision / Recall / F1 are the weighted averages from each model's classification report.")

    html = ['<table class="big"><tr>' + "".join(f"<th>{c}</th>" for c in res.columns) + "</tr>"]
    for _, r in res.iterrows():
        cls = ' class="best"' if r["Model"] == "Logistic Regression" else ""
        cells = f"<td>{r['Model']}</td>" + "".join(
            f"<td>{r[c]:.3f}</td>" for c in res.columns[1:])
        html.append(f"<tr{cls}>{cells}</tr>")
    html.append("</table>")
    st.markdown("".join(html), unsafe_allow_html=True)

    with st.expander("Full classification report for every model"):
        for name, rep in reports.items():
            st.markdown(f"**{name}**")
            st.code(rep)

    st.markdown("---")
    st.markdown('<div class="sub-big">🏆 Best model: Logistic Regression</div>', unsafe_allow_html=True)
    st.markdown("**Model performance for the test set:**")
    st.code(best_report)


# ------------------------------------------------------- page: risk checker
def page_checker(df):
    st.markdown('<div class="sec-title">Heart Risk Checker</div>', unsafe_allow_html=True)
    st.write("Enter the patient's information below. The Logistic Regression model "
             "estimates the probability of heart disease.")
    _, _, _, lg, pre, cols = train_models(df)

    cp_labels = {"ASY": "ASY – Asymptomatic", "ATA": "ATA – Atypical angina",
                 "NAP": "NAP – Non-anginal pain", "TA": "TA – Typical angina"}
    ecg_labels = {"Normal": "Normal", "ST": "ST – ST-T wave abnormality",
                  "LVH": "LVH – Left ventricular hypertrophy"}
    slope_labels = {"Up": "Up – Upsloping", "Flat": "Flat", "Down": "Down – Downsloping"}

    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age (years)", 1, 110, int(df["Age"].median()))
        sex = st.selectbox("Sex", ["M", "F"], format_func=lambda v: {"M": "Male", "F": "Female"}[v])
        cpt = st.selectbox("Chest pain type", sorted(df["ChestPainType"].unique()),
                           format_func=lambda v: cp_labels.get(v, v))
        rbp = st.number_input("Resting blood pressure (mm Hg)", 60, 250, int(df["RestingBP"].median()))
    with c2:
        chol = st.number_input("Cholesterol (mg/dl)", 80, 700, int(df["Cholesterol"].median()))
        fbs = st.selectbox("Fasting blood sugar", [0, 1],
                           format_func=lambda v: "Normal (≤ 120 mg/dl)" if v == 0 else "High (> 120 mg/dl)")
        ecg = st.selectbox("Resting ECG", sorted(df["RestingECG"].unique()),
                           format_func=lambda v: ecg_labels.get(v, v))
        maxhr = st.number_input("Max heart rate (bpm)", 50, 230, int(df["MaxHR"].median()))
    with c3:
        ang = st.selectbox("Exercise-induced angina", ["N", "Y"],
                           format_func=lambda v: "Yes" if v == "Y" else "No")
        oldpeak = st.number_input("Oldpeak (ST depression)", 0.0, 8.0,
                                  float(round(df["Oldpeak"].median(), 1)), step=0.1)
        slope = st.selectbox("ST slope", sorted(df["ST_Slope"].unique()),
                             format_func=lambda v: slope_labels.get(v, v))

    if st.button("Check heart risk", type="primary"):
        row = pd.DataFrame([{
            "Age": age, "Sex": sex, "ChestPainType": cpt, "RestingBP": rbp,
            "Cholesterol": chol, "FastingBS": fbs, "RestingECG": ecg, "MaxHR": maxhr,
            "ExerciseAngina": ang, "Oldpeak": oldpeak, "ST_Slope": slope,
        }])[cols]
        prob = float(lg.predict_proba(pre.transform(row))[0, 1]) * 100

        if prob < 30:
            title, color, msg = "Low risk", "#2E7D32", "The inputs are not consistent with heart disease."
        elif prob < 60:
            title, color, msg = "Moderate risk", "#EF8F00", "Some indicators point toward heart disease. A check-up is recommended."
        else:
            title, color, msg = "High risk", "#C62828", "The inputs are strongly consistent with heart disease. Please consult a cardiologist."

        a, b = st.columns([1, 1.2])
        with a:
            st.markdown(
                f'<div class="result-card" style="background:{color}">'
                f"<h2>{title}</h2><p>Estimated probability of heart disease: "
                f"<b>{prob:.1f}%</b></p><p style='margin-top:8px'>{msg}</p></div>",
                unsafe_allow_html=True)
        with b:
            g = go.Figure(go.Indicator(
                mode="gauge+number", value=prob, number={"suffix": "%", "valueformat": ".1f"},
                title={"text": "Heart disease probability"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                       "steps": [{"range": [0, 30], "color": "#C8E6C9"},
                                 {"range": [30, 60], "color": "#FFE0B2"},
                                 {"range": [60, 100], "color": "#FFCDD2"}]}))
            g.update_layout(height=260, margin=dict(l=20, r=20, t=60, b=10))
            st.plotly_chart(g, width="stretch", theme=None)
        st.markdown('<p class="note">⚠️ Educational tool built from a student project. '
                    'It is not a medical diagnosis.</p>', unsafe_allow_html=True)


# --------------------------------------------------------------------- main
PAGES = {
    "📊  EDA Dashboard": page_eda,
    "🩺  Heart Disease Comparison": page_comparison,
    "🤖  Model Results": page_models,
    "❤️‍🩹  Heart Risk Checker": page_checker,
}
if "page" not in st.session_state:
    st.session_state.page = list(PAGES)[0]

st.markdown(
    f"""
<div class="hero">{HEART_SVG}
  <div>
    <h1>Medical Classification Project</h1>
    <p>Heart Disease Prediction &amp; Analysis</p>
    <span class="tag">ENG: Omar Elkhawaga</span>
  </div>
</div>""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(f'<div class="side-brand">{SIDE_HEART}<div class="side-title">Heart Disease</div><div class="side-sub">Clinical Analytics</div></div>',
                unsafe_allow_html=True)
    for i, name in enumerate(PAGES):
        active = st.session_state.page == name
        if st.button(name, key=f"nav{i}", type="primary" if active else "secondary"):
            st.session_state.page = name
            st.rerun()

data = get_df()
PAGES[st.session_state.page](data)