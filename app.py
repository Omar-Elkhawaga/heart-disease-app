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
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

st.set_page_config(
    page_title="CardioScope | Heart Disease Analytics",
    page_icon="🫀",
    layout="wide",
)

# palette taken from the reference dashboard
CRIMSON = "#C0132E"
CRIMSON_DARK = "#8E0A1F"
ORANGE = "#E8742C"
PINK = "#D4838F"
CARD = "#EBEBEB"
INK = "#1E1E1E"

# ------------------------------------------------------------------ styling
st.markdown(
    """
<style>
/* ---------- page background (soft light-grey gradient) ---------- */
.stApp {background: linear-gradient(135deg,#FCFCFC 0%,#E4E4E4 55%,#D2D2D2 100%) !important;}
[data-testid="stAppViewContainer"], [data-testid="stMain"] {background: transparent !important;}
.block-container {padding-top: 1.2rem; padding-left:7.5rem; padding-right:2rem; max-width: 100%;}
header[data-testid="stHeader"] {background: transparent;}

/* ---------- header ---------- */
.hero {display:flex; align-items:center; gap:26px; padding:2px 8px 6px 8px; margin-bottom:12px;}
.hero svg {flex:none; filter: drop-shadow(0 12px 14px rgba(120,10,30,.35));}
.hero h1 {margin:0; padding:0; font-size:2.5rem; font-weight:800; color:#1E1E1E; letter-spacing:.3px;}
.hero p {margin:4px 0 0 0; font-size:1.1rem; color:#555;}
.hero .tag {display:inline-block; margin-top:10px; padding:4px 16px;
    background:#C0132E; color:#fff; border-radius:20px; font-size:.85rem; font-weight:600;}
.sec-title {font-size:1.5rem; font-weight:800; color:#1E1E1E; margin:4px 0 12px 0;
    border-left:6px solid #C0132E; padding-left:12px;}

/* ---------- default chart card (used by the Comparison page: unchanged) ---------- */
div[data-testid="stPlotlyChart"] {
    background:#F7FBFC; border-radius:14px; padding:0; overflow:hidden;
    box-shadow:0 2px 8px rgba(15,60,70,.12);
}
/* ---------- EDA page: rounded light-grey cards like the reference ---------- */
.st-key-eda div[data-testid="stPlotlyChart"],
.st-key-models div[data-testid="stPlotlyChart"] {
    background:#EBEBEB; border-radius:30px; padding:8px 12px;
    box-shadow:0 3px 12px rgba(0,0,0,.08);
}

/* ---------- side rail: crimson bar fixed at the left edge, exactly vertically centred ---------- */
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none !important;}
.st-key-rail {
    position:fixed !important; left:0; top:50%; transform:translateY(-50%); z-index:1000;
    width:86px; padding:30px 10px; gap:16px !important; align-items:center;
    background:linear-gradient(180deg,#C8102E 0%,#98091F 100%);
    border-radius:0 44px 44px 0; box-shadow:6px 8px 24px rgba(120,10,30,.35);
}
.st-key-rail .stButton {display:flex; justify-content:center; width:66px;}
.st-key-rail button {
    width:66px; height:66px; min-height:66px; padding:0; margin:0 auto;
    border-radius:22px; border:none; background:transparent !important; box-shadow:none;
    display:flex; align-items:center; justify-content:center; opacity:.85; transition:all .15s;
}
/* every icon is forced to pure white (filter also whitens emoji / glyphs that ignore "color") */
.st-key-rail button *, .st-key-rail button p {
    color:#fff !important; font-size:2.2rem !important; line-height:1 !important; margin:0;
}
.st-key-rail button [data-testid="stMarkdownContainer"] {filter:brightness(0) invert(1);}
.st-key-rail button:hover {
    background:rgba(255,255,255,.2) !important; transform:translateY(-2px); opacity:1;}
.st-key-rail button[kind="primary"],
.st-key-rail button[data-testid="stBaseButton-primary"] {
    background:rgba(255,255,255,.28) !important; opacity:1;
    box-shadow:inset 0 0 0 2px rgba(255,255,255,.9);}

[data-testid="stTooltipContent"], [data-testid="stTooltipContent"] * {
    background:#fff !important; color:#1E1E1E !important;}
[data-testid="stAppDeployButton"], .stAppDeployButton {display:none !important;}

[data-stale="true"] {opacity:1 !important; transition:none !important;}

/* ---------- readable text on every page (works in dark or light browser theme) ---------- */
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
.stApp label, .stApp label p, [data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * {color:#1E1E1E !important;}
.hero p {color:#555 !important;}
.result-card p, .result-card h2 {color:#fff !important;}
[data-testid="stExpander"] details {background:#F2F2F2; border:1px solid #D5D5D5; border-radius:14px;}
div[data-testid="stCode"], div[data-testid="stCode"] pre {background:#F2F2F2 !important; border-radius:12px;}
div[data-testid="stCode"] pre, div[data-testid="stCode"] code, div[data-testid="stCode"] span {
    color:#1E1E1E !important; font-size:1.25rem !important; line-height:1.6;}
/* inputs (Risk Checker) */
div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="select"] > div {
    background:#fff !important; border-color:#CFCFCF !important;}
div[data-baseweb="input"] input, div[data-baseweb="select"] *, [data-testid="stNumberInputContainer"] button {
    color:#1E1E1E !important; -webkit-text-fill-color:#1E1E1E;}
[data-testid="stNumberInputContainer"] button {background:#EEE !important;}
div[data-baseweb="popover"] ul, div[data-baseweb="menu"] {background:#fff !important;}
div[data-baseweb="popover"] li, div[data-baseweb="popover"] li * {color:#1E1E1E !important;}
[data-testid="stMain"] button[kind="primary"], [data-testid="stMain"] button[data-testid="stBaseButton-primary"] {
    background:#C0132E !important; border:none; color:#fff !important;}
[data-testid="stMain"] button[kind="primary"] *, [data-testid="stMain"] button[data-testid="stBaseButton-primary"] * {
    color:#fff !important;}

/* ---------- tables / cards ---------- */
table.big {width:100%; border-collapse:collapse; font-size:1.25rem; background:#F2F2F2;
    border-radius:12px; overflow:hidden; box-shadow:0 2px 8px rgba(0,0,0,.10);}
table.big th {background:#B5122E; color:#fff; padding:14px 16px; text-align:center;}
table.big td {padding:14px 16px; text-align:center; border-bottom:1px solid #DDDDDD; color:#1E1E1E;}
table.big tr.best td {background:#BFE6C8; font-weight:800;}
.sub-big {font-size:1.7rem; font-weight:700; color:#1E1E1E; margin:18px 0 8px 0;}
.result-card {border-radius:16px; padding:22px 26px; color:white; margin-top:10px;
    box-shadow:0 4px 14px rgba(0,0,0,.18);}
.result-card h2 {margin:0 0 6px 0; color:white;}
.result-card p {margin:0; font-size:1.05rem;}
.note {font-size:.85rem; opacity:.8;}
.mcard, .cmcard {background:#EBEBEB; border-radius:30px; padding:22px 30px; box-shadow:0 3px 12px rgba(0,0,0,.08);}
.mrow {display:flex; align-items:center; gap:18px; margin:16px 0;}
.mname {width:120px; font-size:1.25rem; font-weight:700; color:#1E1E1E;}
.mtrack {flex:1; height:22px; background:#D3D3D3; border-radius:12px; overflow:hidden;}
.mfill {height:100%; background:linear-gradient(90deg,#E8742C,#C0132E); border-radius:12px;}
.mval {width:84px; text-align:right; font-size:1.35rem; font-weight:800; color:#C0132E;}
.cmcard h4 {margin:0 0 6px 0; font-size:1.25rem; color:#1E1E1E;}
.cmcard .intro {margin:0 0 14px 0; font-size:1rem; color:#444;}
.cmi {display:flex; gap:12px; align-items:flex-start; margin:10px 0; font-size:1.02rem; color:#1E1E1E;}
.cmi .dot {flex:none; width:14px; height:14px; border-radius:50%; margin-top:5px;}
</style>
""",
    unsafe_allow_html=True,
)

# Anatomical-style heart illustration (inline SVG, no external files needed)
HEART_SVG = " ".join("""
<svg width="150" height="176" viewBox="0 0 220 262" xmlns="http://www.w3.org/2000/svg">
<defs>
<radialGradient id="hbody" cx="35%" cy="30%" r="85%">
<stop offset="0" stop-color="#F0654B"/><stop offset=".45" stop-color="#D2283A"/>
<stop offset="1" stop-color="#7A0A1E"/>
</radialGradient>
<linearGradient id="hves" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#E4503F"/><stop offset="1" stop-color="#A50F27"/>
</linearGradient>
</defs>
<ellipse cx="108" cy="252" rx="58" ry="6" fill="rgba(0,0,0,.18)"/>
<g fill="none" stroke-linecap="round">
<path d="M125 90 C125 42 120 18 92 18 C78 18 70 28 70 48" stroke="#7A0A1E" stroke-width="30"/>
<path d="M125 90 C125 42 120 18 92 18 C78 18 70 28 70 48" stroke="url(#hves)" stroke-width="26"/>
<path d="M120 80 C120 44 116 26 94 24" stroke="#fff" stroke-opacity=".28" stroke-width="6"/>
<path d="M96 84 C90 58 76 48 56 42" stroke="#7A0A1E" stroke-width="24"/>
<path d="M96 84 C90 58 76 48 56 42" stroke="#D9433A" stroke-width="20"/>
<path d="M62 74 C56 50 46 32 40 12" stroke="#7A0A1E" stroke-width="20"/>
<path d="M62 74 C56 50 46 32 40 12" stroke="#C9303A" stroke-width="16"/>
<path d="M165 66 C176 42 190 32 206 28" stroke="#7A0A1E" stroke-width="18"/>
<path d="M165 66 C176 42 190 32 206 28" stroke="#C9303A" stroke-width="14"/>
</g>
<path d="M105 236 C60 206 22 160 28 112 C32 80 52 62 80 62 C95 62 105 70 112 80
C122 66 140 56 160 60 C192 68 202 100 192 135 C180 178 145 208 105 236 Z"
fill="url(#hbody)" stroke="#6A0818" stroke-width="2"/>
<g fill="none" stroke="#7A0A1E" stroke-opacity=".35" stroke-width="1.4" stroke-linecap="round">
<path d="M40 120 C60 150 80 180 100 215"/><path d="M60 82 C48 105 44 130 52 150"/>
<path d="M150 80 C175 100 182 130 170 160"/><path d="M130 100 C150 130 150 165 128 200"/>
</g>
<g fill="none" stroke="#2B4A9E" stroke-linecap="round" stroke-linejoin="round" stroke-width="3.6">
<path d="M80 64 C90 74 100 78 112 84"/>
<path d="M112 84 C110 122 118 164 105 230"/>
<path d="M112 106 C135 108 160 106 186 122"/>
<path d="M111 140 C132 146 150 152 168 170"/>
<path d="M112 100 C95 108 70 110 44 100"/>
<path d="M108 136 C88 142 65 142 40 132"/>
<path d="M114 170 C128 176 140 186 150 198"/>
</g>
<g fill="none" stroke="#2B4A9E" stroke-opacity=".8" stroke-linecap="round" stroke-width="2">
<path d="M150 108 C158 96 166 92 176 94"/><path d="M92 112 C86 124 80 128 70 128"/>
<path d="M140 150 C146 140 154 138 162 140"/>
</g>
<ellipse cx="72" cy="108" rx="14" ry="34" transform="rotate(-18 72 108)" fill="#fff" fill-opacity=".2"/>
<ellipse cx="150" cy="86" rx="9" ry="16" transform="rotate(30 150 86)" fill="#fff" fill-opacity=".14"/>
</svg>
""".split())


def plot(fig, eda=False, light=False, **kw):
    """Make every chart fill its card and stay readable."""
    fig.update_layout(font=dict(size=17), margin=dict(l=60, r=40, t=80, b=60))
    fig.update_traces(number_font_size=84, selector=dict(type="indicator"))
    fig.update_layout(title_font_size=24)
    if eda:
        eda_style(fig)
    if light:
        light_style(fig)
    st.plotly_chart(fig, **kw)


def light_style(fig):
    """Comparison page: plotly's normal light look with black text (never dark)."""
    fig.update_layout(
        template="plotly", paper_bgcolor="#FFFFFF", plot_bgcolor="#E5ECF6",
        font=dict(size=17, color="#000000"), title_font=dict(size=24, color="#000000"),
        legend=dict(font=dict(color="#000000"), title_font=dict(color="#000000")),
    )
    fig.update_xaxes(color="#000000", gridcolor="#FFFFFF", linecolor="#000000")
    fig.update_yaxes(color="#000000", gridcolor="#FFFFFF", linecolor="#000000")
    fig.update_coloraxes(colorbar=dict(tickfont=dict(color="#000000")))


def eda_style(fig):
    """Dashboard look for the EDA page: transparent chart on a grey card, crimson/orange palette."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=16, color="#3A3A3A"),
        title_font=dict(size=21, color=INK), title_x=0.03, title_xanchor="left",
    )
    t = fig.layout.title.text
    if t:
        fig.update_layout(title_text=f"<b>{t}</b>")
    fig.update_traces(number_font_size=70, selector=dict(type="indicator"))
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#BDBDBD")
    fig.update_yaxes(gridcolor="#D3D3D3", zeroline=False, linecolor="#BDBDBD")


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


def _split(df):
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
    return x, y_train, y_test, preprocessor, xtr, xte


@st.cache_resource(show_spinner=False)
def train_lr(df):
    """Fast: only the Logistic Regression used by the Risk Checker (about a second)."""
    x, y_train, _, preprocessor, xtr, _ = _split(df)
    lg = LogisticRegression().fit(xtr, y_train)
    return lg, preprocessor, list(x.columns)


# ---- Results copied exactly from the notebook output (classification_report on the test set).
# Precision / Recall / F1 = the row of class 1 (heart disease); Accuracy = overall.
NB_RESULTS = pd.DataFrame(
    [
        ("Logistic Regression", 0.9, 0.9, 0.92, 0.91),
        ("KNN", 0.85, 0.87, 0.86, 0.87),
        ("SVM", 0.87, 0.88, 0.88, 0.88),
        ("Decision Tree", 0.76, 0.77, 0.8, 0.78),
        ("Random Forest", 0.86, 0.89, 0.86, 0.88),
        ("Gradient Boosting", 0.88, 0.89, 0.88, 0.89),
        ("AdaBoost", 0.89, 0.91, 0.89, 0.9),
        ("XGB", 0.85, 0.88, 0.85, 0.87),
    ],
    columns=["Model", "Accuracy", "Precision", "Recall", "F1-score"],
)

NB_REPORTS = {
    "Logistic Regression": """
              precision    recall  f1-score   support

           0       0.90      0.87      0.88        82
           1       0.90      0.92      0.91       102

    accuracy                           0.90       184
   macro avg       0.90      0.89      0.90       184
weighted avg       0.90      0.90      0.90       184
""",
    "KNN": """
              precision    recall  f1-score   support

           0       0.83      0.84      0.84        82
           1       0.87      0.86      0.87       102

    accuracy                           0.85       184
   macro avg       0.85      0.85      0.85       184
weighted avg       0.85      0.85      0.85       184
""",
    "SVM": """
              precision    recall  f1-score   support

           0       0.85      0.85      0.85        82
           1       0.88      0.88      0.88       102

    accuracy                           0.87       184
   macro avg       0.87      0.87      0.87       184
weighted avg       0.87      0.87      0.87       184
""",
    "Decision Tree": """
              precision    recall  f1-score   support

           0       0.74      0.70      0.72        82
           1       0.77      0.80      0.78       102

    accuracy                           0.76       184
   macro avg       0.75      0.75      0.75       184
weighted avg       0.75      0.76      0.75       184
""",
    "Random Forest": """
              precision    recall  f1-score   support

           0       0.84      0.87      0.85        82
           1       0.89      0.86      0.88       102

    accuracy                           0.86       184
   macro avg       0.86      0.86      0.86       184
weighted avg       0.87      0.86      0.86       184
""",
    "Gradient Boosting": """
              precision    recall  f1-score   support

           0       0.86      0.87      0.86        82
           1       0.89      0.88      0.89       102

    accuracy                           0.88       184
   macro avg       0.87      0.87      0.87       184
weighted avg       0.88      0.88      0.88       184
""",
    "AdaBoost": """
              precision    recall  f1-score   support

           0       0.87      0.89      0.88        82
           1       0.91      0.89      0.90       102

    accuracy                           0.89       184
   macro avg       0.89      0.89      0.89       184
weighted avg       0.89      0.89      0.89       184
""",
    "XGB": """
              precision    recall  f1-score   support

           0       0.82      0.85      0.84        82
           1       0.88      0.85      0.87       102

    accuracy                           0.85       184
   macro avg       0.85      0.85      0.85       184
weighted avg       0.85      0.85      0.85       184
""",
}


@st.cache_resource(show_spinner=False)
def lr_confusion(df):
    """Confusion matrix of the best model (Logistic Regression) on the same 20% test split."""
    _, y_train, y_test, _, xtr, xte = _split(df)
    lg = LogisticRegression().fit(xtr, y_train)
    return confusion_matrix(y_test, lg.predict(xte))


@st.cache_data(show_spinner=False)
def eda_figs(df):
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
                 text="Heart Disease %", line_shape="spline",
                 title="Heart disease rate (%) by age range")
         .update_traces(line_color=CRIMSON, marker=dict(size=12, color=CRIMSON),
                        fill="tozeroy", fillcolor="rgba(212,131,143,.75)",
                        texttemplate="%{text:.1f}%", textposition="top center",
                        cliponaxis=False)
         .update_yaxes(rangemode="tozero")),
        px.bar(gr, x="Heart Disease %", y="Gender", orientation="h",
               color_discrete_sequence=[CRIMSON], text_auto=".1f",
               title="Heart disease rate (%) by gender"),
        px.bar(fbs, x="Fasting Blood Sugar", y="Heart Disease %",
               color_discrete_sequence=[CRIMSON], text_auto=".1f",
               title="Heart disease rate (%) by fasting blood sugar"),
        px.density_heatmap(df, x="Age", y="MaxHR", nbinsx=15, nbinsy=15,
                           color_continuous_scale=[[0, "#F4E1E3"], [0.5, ORANGE], [1, CRIMSON_DARK]],
                           title="Age vs max heart rate"),
        px.scatter(df, x="Age", y="Cholesterol", marginal_x="histogram",
                   marginal_y="box", color_discrete_sequence=[ORANGE], opacity=0.8,
                   title="Age vs cholesterol"),
        px.bar(cpr, x="Chest Pain Type", y="Heart Disease %",
               color="Heart Disease %",
               color_continuous_scale=[[0, "#F2A65A"], [1, "#B5122E"]],
               text_auto=".1f", title="Heart disease rate (%) by chest pain type"),
    ]
    return figs


# ---------------------------------------------------------------- page: EDA
def page_eda(df):
    st.markdown('<div class="sec-title">EDA Dashboard</div>', unsafe_allow_html=True)
    PC = dict(width="stretch", theme=None, eda=True)

    # ---- row 1: 4 KPIs
    hd_pct = df["HeartDisease"].mean() * 100
    avg_chol = df["Cholesterol"].mean()
    avg_hr = df["MaxHR"].mean()
    gp = (df["Sex"].value_counts(normalize=True) * 100).reset_index()
    gp["Sex"] = gp["Sex"].map({"M": "Male", "F": "Female"})
    gp.columns = ["Gender", "Percent"]

    def kpi_title(text):
        return {"text": text, "font": {"size": 20, "color": "#555555"}}

    with st.container(key="eda"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            fig = go.Figure(go.Indicator(
                mode="number", value=hd_pct,
                title=kpi_title("People with heart disease"),
                number={"suffix": "%", "valueformat": ".1f", "font": {"color": CRIMSON}}))
            fig.update_layout(height=300)
            plot(fig, **PC)
        with c2:
            fig = go.Figure(go.Indicator(
                mode="number", value=avg_chol,
                title=kpi_title("Average cholesterol"),
                number={"valueformat": ".1f", "font": {"color": INK}}))
            fig.update_layout(height=300)
            plot(fig, **PC)
        with c3:
            fig = go.Figure(go.Indicator(
                mode="number", value=avg_hr,
                title=kpi_title("Average max heart rate"),
                number={"valueformat": ".1f", "font": {"color": INK}}))
            fig.update_layout(height=300)
            plot(fig, **PC)
        with c4:
            fig = px.pie(gp, names="Gender", values="Percent", hole=0.4,
                         color_discrete_sequence=[CRIMSON, ORANGE],
                         title="Gender percentage in the data")
            fig.update_traces(marker_line_color=CARD, marker_line_width=3)
            fig.update_layout(height=300)
            plot(fig, **PC)

        figs = eda_figs(df)
        for i in range(0, len(figs), 2):
            c1, c2 = st.columns(2)
            for col, fig in zip((c1, c2), figs[i:i + 2]):
                with col:
                    fig.update_layout(height=620)
                    plot(fig, **PC)


@st.cache_data(show_spinner=False)
def comparison_figs(df):
    status = {0: "Healthy", 1: "Heart Disease"}
    colors = {"Healthy": "green", "Heart Disease": "red"}
    d = df.assign(Status=df["HeartDisease"].map(status))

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
    return figs


# ------------------------------------------------------- page: comparison
def page_comparison(df):
    st.markdown('<div class="sec-title">Heart Disease Comparison</div>', unsafe_allow_html=True)
    PC = dict(width="stretch", theme=None, light=True)
    H = 620
    figs = comparison_figs(df)
    for i in range(0, len(figs), 2):
        c1, c2 = st.columns(2)
        for col, fig in zip((c1, c2), figs[i:i + 2]):
            with col:
                fig.update_layout(height=H)
                plot(fig, **PC)


# ------------------------------------------------------------- page: models
def page_models(df):
    st.markdown('<div class="sec-title">Model Results</div>', unsafe_allow_html=True)
    res, reports, cm = NB_RESULTS, NB_REPORTS, lr_confusion(df)

    st.markdown('<div class="sub-big">Models comparison (test set)</div>', unsafe_allow_html=True)
    st.caption("Precision / Recall / F1 are for class 1 (heart disease), exactly as printed in the notebook. Accuracy is overall.")

    html = ['<table class="big"><tr>' + "".join(f"<th>{c}</th>" for c in res.columns) + "</tr>"]
    for _, r in res.iterrows():
        cls = ' class="best"' if r["Model"] == "Logistic Regression" else ""
        cells = f"<td>{r['Model']}</td>" + "".join(
            f"<td>{r[c]:.2f}</td>" for c in res.columns[1:])
        html.append(f"<tr{cls}>{cells}</tr>")
    html.append("</table>")
    st.markdown("".join(html), unsafe_allow_html=True)

    with st.expander("Full classification report for every model"):
        for name, rep in reports.items():
            st.markdown(f"**{name}**")
            st.code(rep)

    st.markdown("---")
    st.markdown('<div class="sub-big">🏆 Best model: Logistic Regression</div>', unsafe_allow_html=True)
    best = res[res["Model"] == "Logistic Regression"].iloc[0]
    rows = "".join(
        f'<div class="mrow"><span class="mname">{k}</span>'
        f'<div class="mtrack"><div class="mfill" style="width:{best[k] * 100:.1f}%"></div></div>'
        f'<span class="mval">{best[k]:.2f}</span></div>'
        for k in ["Accuracy", "Precision", "Recall", "F1-score"])
    st.markdown(f'<div class="mcard">{rows}</div>', unsafe_allow_html=True)

    st.markdown('<div class="sub-big">Confusion matrix</div>', unsafe_allow_html=True)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    items = [
        ("#2E7D32", "True Negative", tn, "healthy people correctly called healthy"),
        ("#E8742C", "False Positive", fp, "healthy people wrongly flagged as sick (false alarm)"),
        ("#C0132E", "False Negative", fn, "sick patients the model missed, the most dangerous error"),
        ("#2E7D32", "True Positive", tp, "sick patients correctly detected"),
    ]
    info = "".join(
        f'<div class="cmi"><span class="dot" style="background:{c}"></span>'
        f"<div><b>{n}: {v}</b> &ndash; {t}</div></div>" for c, n, v, t in items)
    labels = ["Healthy", "Heart Disease"]
    fig = px.imshow(cm, x=labels, y=labels, text_auto=True,
                    color_continuous_scale=[[0, "#F4E1E3"], [1, CRIMSON]],
                    labels=dict(x="Predicted", y="Actual"),
                    title="Logistic Regression: predicted vs actual")
    fig.update_traces(textfont_size=34)
    fig.update_coloraxes(showscale=False)
    fig.update_layout(height=430)
    with st.container(key="models"):
        a, b = st.columns([1.1, 1])
        with a:
            plot(fig, eda=True, width="stretch", theme=None)
        with b:
            st.markdown(
                '<div class="cmcard"><h4>What does it explain?</h4>'
                '<p class="intro">It compares what the model predicted with the real diagnosis, '
                "so you see not only how often it is right, but which kind of mistakes it makes.</p>"
                f"{info}</div>", unsafe_allow_html=True)


# ------------------------------------------------------- page: risk checker
def page_checker(df):
    st.markdown('<div class="sec-title">Heart Risk Checker</div>', unsafe_allow_html=True)
    st.write("Enter the patient's information below. The Logistic Regression model "
             "estimates the probability of heart disease.")
    lg, pre, cols = train_lr(df)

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
# page name -> (function, icon shown on the side rail)
PAGES = {
    "EDA Dashboard": (page_eda, ":material/monitoring:"),
    "Heart Disease Comparison": (page_comparison, ":material/compare_arrows:"),
    "Model Results": (page_models, ":material/psychology:"),
    "Heart Risk Checker": (page_checker, ":material/monitor_heart:"),
}
def go_to(name):
    st.session_state.page = name


if "page" not in st.session_state:
    st.session_state.page = list(PAGES)[0]

st.markdown(
    f"""
<div class="hero">{HEART_SVG}
  <div>
    <h1>CardioScope</h1>
    <p>Heart Disease Prediction &amp; Analysis</p>
    <span class="tag">ENG: Omar Elkhawaga</span>
  </div>
</div>""",
    unsafe_allow_html=True,
)

with st.container(key="rail"):
    for i, (name, (_fn, icon)) in enumerate(PAGES.items()):
        active = st.session_state.page == name
        st.button(icon, key=f"nav{i}", help=name, type="primary" if active else "secondary",
                  on_click=go_to, args=(name,))

data = get_df()
PAGES[st.session_state.page][0](data)