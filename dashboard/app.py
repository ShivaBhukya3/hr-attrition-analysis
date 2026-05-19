"""
HR Analytics Dashboard — TechCorp Solutions Pvt. Ltd.
Multi-page Streamlit dashboard for Employee Attrition Analysis.
"""

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Path setup — dashboard runs from the repo root or the dashboard/ folder
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Bootstrap — generate data & model if not present (Railway / cloud deploy)
# ---------------------------------------------------------------------------
def _bootstrap():
    raw_path = ROOT / "data" / "raw" / "hr_attrition_data.csv"
    cleaned_path = ROOT / "data" / "processed" / "cleaned_data.csv"
    featured_path = ROOT / "data" / "processed" / "featured_data.csv"
    model_path = ROOT / "models" / "attrition_model.pkl"

    if not raw_path.exists():
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "data" / "generate_data.py")], check=True)

    if not cleaned_path.exists() or not featured_path.exists():
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "src" / "data_cleaner.py")], check=True)
        subprocess.run([sys.executable, str(ROOT / "src" / "feature_engineering.py")], check=True)

    if not model_path.exists():
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "src" / "predictive_model.py")], check=True)

_bootstrap()

from src.attrition_analyzer import AttritionAnalyzer
from src.data_cleaner import DataCleaner
from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.insights_generator import InsightsGenerator
from src.predictive_model import AttritionPredictor

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CONFIG_PATH = str(ROOT / "config" / "config.yaml")
with open(CONFIG_PATH) as f:
    CFG = yaml.safe_load(f)

THEME = CFG["dashboard"]["theme"]
PLOTLY_TPL = THEME["plotly_template"]

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=CFG["dashboard"]["page_title"],
    page_icon=CFG["dashboard"]["page_icon"],
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(f"""
<style>
    .main {{ background-color: {THEME['background']}; color: {THEME['text_color']}; }}
    .block-container {{ padding-top: 1rem; }}
    [data-testid="stSidebar"] {{ background-color: #111130; }}
    .metric-card {{
        background-color: {THEME['card_background']};
        border-radius: 12px;
        padding: 18px 20px;
        margin: 5px 0;
        border-left: 4px solid {THEME['primary_accent']};
        box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    }}
    .metric-title {{ font-size: 13px; color: {THEME['secondary_text']}; margin-bottom: 4px; }}
    .metric-value {{ font-size: 26px; font-weight: bold; color: {THEME['text_color']}; }}
    .metric-delta {{ font-size: 12px; margin-top: 2px; }}
    .delta-pos {{ color: {THEME['danger_color']}; }}
    .delta-neg {{ color: {THEME['success_color']}; }}
    .section-header {{
        color: {THEME['primary_accent']};
        font-size: 20px;
        font-weight: bold;
        border-bottom: 2px solid {THEME['primary_accent']};
        padding-bottom: 8px;
        margin: 20px 0 15px 0;
    }}
    .insight-card {{
        background-color: {THEME['card_background']};
        border-radius: 10px;
        padding: 15px 18px;
        margin: 8px 0;
        border-left: 4px solid {THEME['warning_color']};
    }}
    .rec-card {{
        background-color: {THEME['card_background']};
        border-radius: 10px;
        padding: 15px 18px;
        margin: 8px 0;
        border-left: 4px solid {THEME['success_color']};
    }}
    div[data-testid="stMetricValue"] {{ font-size: 28px !important; }}
    .stSelectbox label, .stMultiSelect label, .stSlider label {{
        color: {THEME['secondary_text']} !important;
        font-size: 13px;
    }}
    h1, h2, h3 {{ color: {THEME['text_color']} !important; }}
    .stPlotlyChart {{ border-radius: 10px; overflow: hidden; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data():
    loader = DataLoader(CONFIG_PATH)
    cleaner = DataCleaner(CONFIG_PATH)
    fe = FeatureEngineer(CONFIG_PATH)
    raw = loader.load_raw_data()
    cleaned = cleaner.run_pipeline(raw.copy())
    featured = fe.run_pipeline(cleaned.copy())
    return raw, cleaned, featured


@st.cache_resource(show_spinner=False)
def load_model_and_predictor(featured):
    predictor = AttritionPredictor(CONFIG_PATH)
    model_path = ROOT / CFG["paths"]["model_output"]
    if model_path.exists():
        predictor.best_model = joblib.load(model_path)
        # Rebuild feature names
        drop_cols = ["Attrition", "AttritionFlag", "AttritionRiskScore", "RiskCategory"]
        predictor.feature_names = [
            c for c in featured.select_dtypes(include=[np.number]).columns
            if c not in drop_cols
        ]
        X_all = featured[predictor.feature_names].values
        predictor.scaler.fit(X_all)
    return predictor


with st.spinner("Loading HR data..."):
    raw_df, cleaned_df, featured_df = load_data()

predictor = load_model_and_predictor(featured_df)
analyzer = AttritionAnalyzer(CONFIG_PATH)
insights_gen = InsightsGenerator(CONFIG_PATH)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"""
    <div style='text-align:center; padding: 15px 0;'>
        <div style='font-size:40px;'>👥</div>
        <div style='font-size:16px; font-weight:bold; color:{THEME["primary_accent"]};'>
            TechCorp Solutions
        </div>
        <div style='font-size:11px; color:{THEME["secondary_text"]};'>
            HR Analytics Dashboard
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Navigation")
    page = st.radio(
        "",
        options=[
            "📊 Executive Summary",
            "👥 Employee Demographics",
            "💼 Job & Performance",
            "💰 Compensation Analysis",
            "🔮 Attrition Risk Predictor",
            "📋 Insights & Recommendations",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### Global Filters")

    all_depts = sorted(featured_df["Department"].unique().tolist())
    sel_depts = st.multiselect("Department", all_depts, default=all_depts)

    sel_gender = st.multiselect("Gender", ["Male", "Female"], default=["Male", "Female"])

    age_min, age_max = int(featured_df["Age"].min()), int(featured_df["Age"].max())
    sel_age = st.slider("Age Range", age_min, age_max, (age_min, age_max))

    all_levels = sorted(featured_df["JobLevel"].unique().tolist())
    sel_levels = st.multiselect("Job Level", all_levels, default=all_levels)

    st.markdown("---")
    st.caption(f"Data updated: {pd.Timestamp.now().strftime('%Y-%m-%d')}")

    # Download button
    csv = featured_df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Data (CSV)", csv, "hr_attrition_data.csv", "text/csv")


# ---------------------------------------------------------------------------
# Apply filters
# ---------------------------------------------------------------------------
mask = (
    featured_df["Department"].isin(sel_depts)
    & featured_df["Gender"].isin(sel_gender)
    & featured_df["Age"].between(sel_age[0], sel_age[1])
    & featured_df["JobLevel"].isin(sel_levels)
)
df = featured_df[mask].copy()

if df.empty:
    st.warning("No data matches the selected filters. Please adjust the sidebar filters.")
    st.stop()

kpis = insights_gen.get_executive_kpis(df)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def metric_card(title: str, value: str, delta: str = "", delta_type: str = "neutral"):
    delta_class = {"pos": "delta-pos", "neg": "delta-neg", "neutral": ""}.get(delta_type, "")
    delta_html = f'<div class="metric-delta {delta_class}">{delta}</div>' if delta else ""
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">{title}</div>
        <div class="metric-value">{value}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)


def dark_fig(fig):
    fig.update_layout(
        template=PLOTLY_TPL,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26,26,46,0.8)",
        font=dict(color=THEME["text_color"], family="Arial"),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


# ===========================================================================
# PAGE 1 — Executive Summary
# ===========================================================================
if page == "📊 Executive Summary":
    st.markdown(f'<div class="section-header">📊 Executive Summary</div>', unsafe_allow_html=True)
    st.markdown(f"**{CFG['company']['name']}** | Workforce Intelligence Overview")

    # KPI Row
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        metric_card("Total Employees", f"{kpis['total_employees']:,}")
    with c2:
        metric_card("Attritors", f"{kpis['attritors']:,}", "Left the company", "pos")
    with c3:
        delta_pct = kpis['vs_benchmark_pct']
        dt = "pos" if delta_pct > 0 else "neg"
        metric_card("Attrition Rate", f"{kpis['attrition_rate_pct']}%",
                    f"{delta_pct:+.1f}% vs benchmark", dt)
    with c4:
        metric_card("Avg Monthly Income", f"₹{kpis['avg_monthly_income_inr']:,.0f}")
    with c5:
        metric_card("Avg Job Satisfaction", f"{kpis['avg_job_satisfaction']}/4.0")
    with c6:
        metric_card("Avg Tenure", f"{kpis['avg_tenure_years']} yrs")

    st.markdown("")

    # Row 2 — Gauge + Donut + Trend
    col1, col2, col3 = st.columns([1, 1, 1.5])

    with col1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=kpis["attrition_rate_pct"],
            delta={"reference": kpis["industry_benchmark_pct"],
                   "increasing": {"color": THEME["danger_color"]},
                   "decreasing": {"color": THEME["success_color"]}},
            number={"suffix": "%", "font": {"size": 36, "color": THEME["text_color"]}},
            gauge={
                "axis": {"range": [0, 30], "tickcolor": THEME["text_color"]},
                "bar": {"color": THEME["primary_accent"]},
                "steps": [
                    {"range": [0, 10], "color": "#1a3a2a"},
                    {"range": [10, 20], "color": "#3a2a1a"},
                    {"range": [20, 30], "color": "#3a1a1a"},
                ],
                "threshold": {
                    "line": {"color": THEME["warning_color"], "width": 3},
                    "thickness": 0.85,
                    "value": kpis["industry_benchmark_pct"],
                },
            },
            title={"text": "Attrition Rate", "font": {"size": 14, "color": THEME["secondary_text"]}},
        ))
        gauge = dark_fig(gauge)
        gauge.update_layout(height=260, margin=dict(l=20, r=20, t=30, b=10))
        st.plotly_chart(gauge, use_container_width=True)

    with col2:
        donut = go.Figure(go.Pie(
            labels=["Retained", "Left"],
            values=[kpis["retained"], kpis["attritors"]],
            hole=0.65,
            marker=dict(colors=[THEME["success_color"], THEME["danger_color"]],
                        line=dict(color="#0a0a1a", width=2)),
            textfont=dict(color=THEME["text_color"]),
        ))
        donut.update_layout(
            showlegend=True,
            height=260,
            annotations=[dict(text=f"{kpis['attrition_rate_pct']}%",
                               x=0.5, y=0.5, font_size=22, showarrow=False,
                               font_color=THEME["text_color"])],
            legend=dict(font=dict(color=THEME["text_color"])),
        )
        donut = dark_fig(donut)
        donut.update_layout(title=dict(text="Attrition Split", font=dict(color=THEME["text_color"])))
        st.plotly_chart(donut, use_container_width=True)

    with col3:
        np.random.seed(42)
        months = pd.date_range("2023-01-01", periods=12, freq="ME")
        base_rate = kpis["attrition_rate_pct"]
        monthly_rates = base_rate + np.random.normal(0, 1.5, 12)
        monthly_rates = np.clip(monthly_rates, 0, 30)
        trend_fig = go.Figure()
        trend_fig.add_trace(go.Scatter(
            x=months.strftime("%b %Y"), y=monthly_rates,
            mode="lines+markers",
            line=dict(color=THEME["primary_accent"], width=3),
            marker=dict(size=7, color=THEME["primary_accent"]),
            fill="tozeroy",
            fillcolor=f"rgba(108,99,255,0.15)",
            name="Monthly Rate",
        ))
        trend_fig.add_hline(y=kpis["industry_benchmark_pct"], line_dash="dash",
                            line_color=THEME["warning_color"],
                            annotation_text="Benchmark",
                            annotation_font_color=THEME["warning_color"])
        trend_fig = dark_fig(trend_fig)
        trend_fig.update_layout(
            title="Simulated Monthly Attrition Trend",
            xaxis_title="Month", yaxis_title="Rate (%)",
            height=260,
        )
        st.plotly_chart(trend_fig, use_container_width=True)

    # Row 3 — Department + Job Role
    col1, col2 = st.columns(2)

    with col1:
        dept_df = analyzer.attrition_by_department(df)
        fig_dept = px.bar(
            dept_df, x="Department", y="AttritionRate_pct",
            color="AttritionRate_pct",
            color_continuous_scale=["#00e676", "#ffa726", "#ef5350"],
            text="AttritionRate_pct",
            title="Attrition Rate by Department",
        )
        fig_dept.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_dept.add_hline(y=15, line_dash="dash", line_color=THEME["warning_color"],
                           annotation_text="Benchmark 15%")
        fig_dept = dark_fig(fig_dept)
        fig_dept.update_layout(coloraxis_showscale=False, yaxis_title="Attrition Rate (%)")
        st.plotly_chart(fig_dept, use_container_width=True)

    with col2:
        role_df = analyzer.attrition_by_jobrole(df).head(10)
        fig_role = px.bar(
            role_df, y="JobRole", x="AttritionRate_pct",
            orientation="h",
            color="AttritionRate_pct",
            color_continuous_scale=["#00e676", "#ffa726", "#ef5350"],
            text="AttritionRate_pct",
            title="Attrition Rate by Job Role (Top 10)",
        )
        fig_role.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_role = dark_fig(fig_role)
        fig_role.update_layout(coloraxis_showscale=False, xaxis_title="Attrition Rate (%)")
        st.plotly_chart(fig_role, use_container_width=True)


# ===========================================================================
# PAGE 2 — Employee Demographics
# ===========================================================================
elif page == "👥 Employee Demographics":
    st.markdown('<div class="section-header">👥 Employee Demographics</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            df, x="Age", color="Attrition",
            barmode="overlay",
            color_discrete_map={"No": THEME["success_color"], "Yes": THEME["danger_color"]},
            title="Age Distribution by Attrition Status",
            opacity=0.75, nbins=25,
        )
        fig = dark_fig(fig)
        fig.update_layout(xaxis_title="Age", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        gender_att = df.groupby(["Gender", "Attrition"]).size().reset_index(name="Count")
        fig = px.bar(
            gender_att, x="Gender", y="Count", color="Attrition",
            barmode="group",
            color_discrete_map={"No": THEME["success_color"], "Yes": THEME["danger_color"]},
            title="Gender vs Attrition",
        )
        fig = dark_fig(fig)
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        ms_att = df.groupby("MaritalStatus").apply(
            lambda x: (x["AttritionFlag"].sum() / len(x)) * 100
        ).reset_index(name="AttritionRate")
        fig = px.bar(
            ms_att, x="MaritalStatus", y="AttritionRate",
            color="AttritionRate",
            color_continuous_scale=["#00e676", "#ffa726", "#ef5350"],
            text=ms_att["AttritionRate"].round(1),
            title="Marital Status vs Attrition Rate",
        )
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig = dark_fig(fig)
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        ef_att = df.groupby("EducationField").apply(
            lambda x: (x["AttritionFlag"].sum() / len(x)) * 100
        ).reset_index(name="AttritionRate")
        ef_att = ef_att.sort_values("AttritionRate", ascending=True)
        fig = px.bar(
            ef_att, y="EducationField", x="AttritionRate",
            orientation="h",
            color="AttritionRate",
            color_continuous_scale=["#00e676", "#ffa726", "#ef5350"],
            title="Education Field vs Attrition Rate",
            text=ef_att["AttritionRate"].round(1),
        )
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig = dark_fig(fig)
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.box(
            df, x="Attrition", y="DistanceFromHome",
            color="Attrition",
            color_discrete_map={"No": THEME["success_color"], "Yes": THEME["danger_color"]},
            title="Distance from Home by Attrition Status",
            points="outliers",
        )
        fig = dark_fig(fig)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        dept_counts = df["Department"].value_counts().reset_index()
        dept_counts.columns = ["Department", "Count"]
        role_counts = df.groupby(["Department", "JobRole"]).size().reset_index(name="Count")
        fig = px.treemap(
            role_counts, path=["Department", "JobRole"], values="Count",
            color="Count",
            color_continuous_scale=px.colors.sequential.Purples,
            title="Department & Role Headcount Treemap",
        )
        fig = dark_fig(fig)
        fig.update_layout(margin=dict(t=40, l=0, r=0, b=0))
        st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# PAGE 3 — Job & Performance Analysis
# ===========================================================================
elif page == "💼 Job & Performance":
    st.markdown('<div class="section-header">💼 Job & Performance Analysis</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        sat_att = df.groupby("JobSatisfaction").apply(
            lambda x: (x["AttritionFlag"].sum() / len(x)) * 100
        ).reset_index(name="AttritionRate")
        sat_att["Label"] = sat_att["JobSatisfaction"].map({1: "1-Low", 2: "2-Medium", 3: "3-High", 4: "4-Very High"})
        fig = px.bar(
            sat_att, x="Label", y="AttritionRate",
            color="AttritionRate",
            color_continuous_scale=["#00e676", "#ffa726", "#ef5350"],
            text=sat_att["AttritionRate"].round(1),
            title="Job Satisfaction vs Attrition Rate",
        )
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig = dark_fig(fig)
        fig.update_layout(coloraxis_showscale=False, xaxis_title="Satisfaction Level", yaxis_title="Attrition Rate (%)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        wlb_att = df.groupby("WorkLifeBalance").apply(
            lambda x: (x["AttritionFlag"].sum() / len(x)) * 100
        ).reset_index(name="AttritionRate")
        wlb_att["Label"] = wlb_att["WorkLifeBalance"].map({1: "1-Bad", 2: "2-Good", 3: "3-Better", 4: "4-Best"})
        fig = px.bar(
            wlb_att, x="Label", y="AttritionRate",
            color="AttritionRate",
            color_continuous_scale=["#00e676", "#ffa726", "#ef5350"],
            text=wlb_att["AttritionRate"].round(1),
            title="Work-Life Balance vs Attrition Rate",
        )
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig = dark_fig(fig)
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        ot_rate = df.groupby("OverTime").apply(
            lambda x: (x["AttritionFlag"].sum() / len(x)) * 100
        ).reset_index(name="AttritionRate")
        ot_rate["OT_Label"] = ot_rate["OverTime"].map({0: "No Overtime", 1: "Works Overtime"})
        fig = px.bar(
            ot_rate, x="OT_Label", y="AttritionRate",
            color="OT_Label",
            color_discrete_map={"No Overtime": THEME["success_color"], "Works Overtime": THEME["danger_color"]},
            text=ot_rate["AttritionRate"].round(1),
            title="OverTime Impact on Attrition",
        )
        fig.update_traces(texttemplate="%{text}%", textposition="outside", textfont_size=16)
        fig = dark_fig(fig)
        fig.update_layout(showlegend=False, yaxis_title="Attrition Rate (%)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        jl_att = df.groupby("JobLevel").apply(
            lambda x: (x["AttritionFlag"].sum() / len(x)) * 100
        ).reset_index(name="AttritionRate")
        fig = px.line(
            jl_att, x="JobLevel", y="AttritionRate",
            markers=True, title="Job Level vs Attrition Rate",
            color_discrete_sequence=[THEME["primary_accent"]],
        )
        fig.add_hline(y=15, line_dash="dash", line_color=THEME["warning_color"],
                      annotation_text="Benchmark")
        fig = dark_fig(fig)
        fig.update_layout(xaxis_title="Job Level (1=Junior, 5=Executive)", yaxis_title="Attrition Rate (%)")
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.box(
            df, x="Attrition", y="YearsSinceLastPromotion",
            color="Attrition",
            color_discrete_map={"No": THEME["success_color"], "Yes": THEME["danger_color"]},
            title="Years Since Last Promotion vs Attrition",
            points="outliers",
        )
        fig = dark_fig(fig)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.scatter(
            df, x="TrainingTimesLastYear", y="AttritionFlag",
            color="Department",
            title="Training Times vs Attrition",
            opacity=0.6,
            color_discrete_sequence=px.colors.qualitative.Vivid,
        )
        fig = dark_fig(fig)
        fig.update_layout(yaxis=dict(tickvals=[0, 1], ticktext=["No", "Yes"]))
        st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# PAGE 4 — Compensation Analysis
# ===========================================================================
elif page == "💰 Compensation Analysis":
    st.markdown('<div class="section-header">💰 Compensation Analysis</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            df, x="MonthlyIncome", color="Attrition",
            barmode="overlay",
            color_discrete_map={"No": THEME["success_color"], "Yes": THEME["danger_color"]},
            title="Monthly Income Distribution by Attrition",
            nbins=40, opacity=0.75,
        )
        fig = dark_fig(fig)
        fig.update_layout(xaxis_title="Monthly Income (INR)", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        inc_df = analyzer.attrition_by_income_band(df)
        inc_df["IncomeBand"] = inc_df["IncomeBand"].astype(str)
        fig = px.bar(
            inc_df, x="IncomeBand", y="AttritionRate_pct",
            color="AttritionRate_pct",
            color_continuous_scale=["#00e676", "#ffa726", "#ef5350"],
            text=inc_df["AttritionRate_pct"].round(1),
            title="Attrition Rate by Income Band",
        )
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig = dark_fig(fig)
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.scatter(
            df, x="PercentSalaryHike", y="AttritionFlag",
            color="Department",
            title="Salary Hike % vs Attrition",
            color_discrete_sequence=px.colors.qualitative.Vivid,
            opacity=0.6,
        )
        fig = dark_fig(fig)
        fig.update_layout(yaxis=dict(tickvals=[0, 1], ticktext=["No", "Yes"]))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        so_att = df.groupby("StockOptionLevel").apply(
            lambda x: (x["AttritionFlag"].sum() / len(x)) * 100
        ).reset_index(name="AttritionRate")
        fig = px.bar(
            so_att, x="StockOptionLevel", y="AttritionRate",
            color="AttritionRate",
            color_continuous_scale=["#00e676", "#ffa726", "#ef5350"],
            text=so_att["AttritionRate"].round(1),
            title="Stock Option Level vs Attrition Rate",
        )
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig = dark_fig(fig)
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        dept_income = df.groupby("Department")["MonthlyIncome"].mean().reset_index()
        fig = px.bar(
            dept_income, x="Department", y="MonthlyIncome",
            color="MonthlyIncome",
            color_continuous_scale=px.colors.sequential.Purples,
            text=dept_income["MonthlyIncome"].round(0),
            title="Avg Monthly Income by Department",
        )
        fig.update_traces(texttemplate="₹%{text:,.0f}", textposition="outside")
        fig = dark_fig(fig)
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.box(
            df, x="JobRole", y="MonthlyIncome",
            color="Department",
            title="Monthly Income by Job Role",
            color_discrete_sequence=px.colors.qualitative.Vivid,
        )
        fig = dark_fig(fig)
        fig.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# PAGE 5 — Attrition Risk Predictor
# ===========================================================================
elif page == "🔮 Attrition Risk Predictor":
    st.markdown('<div class="section-header">🔮 Employee Attrition Risk Predictor</div>', unsafe_allow_html=True)
    st.markdown("Enter employee details below to assess their attrition risk.")

    with st.form("risk_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.slider("Age", 18, 65, 32)
            monthly_income = st.number_input("Monthly Income (INR)", 10000, 200000, 35000, step=1000)
            job_satisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4],
                                            format_func=lambda x: f"{x} — {['Low','Medium','High','Very High'][x-1]}")
            work_life_balance = st.selectbox("Work-Life Balance", [1, 2, 3, 4],
                                             format_func=lambda x: f"{x} — {['Bad','Good','Better','Best'][x-1]}")

        with col2:
            department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
            job_level = st.selectbox("Job Level", [1, 2, 3, 4, 5])
            overtime = st.selectbox("Works OverTime?", ["No", "Yes"])
            years_at_company = st.slider("Years at Company", 0, 40, 3)

        with col3:
            years_since_promo = st.slider("Years Since Last Promotion", 0, 15, 2)
            distance = st.slider("Distance from Home (km)", 1, 29, 10)
            num_companies = st.slider("Companies Worked Before", 0, 9, 2)
            business_travel = st.selectbox("Business Travel",
                                           ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])

        submit = st.form_submit_button("🔍 Predict Attrition Risk", use_container_width=True)

    if submit:
        # Rule-based risk score
        risk_score = 0
        if overtime == "Yes":
            risk_score += 20
        if job_satisfaction == 1:
            risk_score += 15
        if work_life_balance == 1:
            risk_score += 15
        if years_since_promo > 5:
            risk_score += 10
        if distance > 20:
            risk_score += 10
        if num_companies > 5:
            risk_score += 10
        if age < 30:
            risk_score += 10
        if business_travel == "Travel_Frequently":
            risk_score += 10
        risk_score = min(risk_score, 100)

        if risk_score < 30:
            risk_cat, color, emoji = "Low Risk", "#00e676", "🟢"
        elif risk_score < 60:
            risk_cat, color, emoji = "Medium Risk", "#ffa726", "🟡"
        else:
            risk_cat, color, emoji = "High Risk", "#ef5350", "🔴"

        # ML probability if model is loaded
        ml_prob = None
        if predictor.best_model is not None:
            try:
                emp = {
                    "Age": age, "MonthlyIncome": monthly_income,
                    "JobSatisfaction": job_satisfaction, "WorkLifeBalance": work_life_balance,
                    "JobLevel": job_level, "OverTime": 1 if overtime == "Yes" else 0,
                    "YearsAtCompany": years_at_company,
                    "YearsSinceLastPromotion": years_since_promo,
                    "DistanceFromHome": distance, "NumCompaniesWorked": num_companies,
                }
                result = predictor.predict_attrition_risk(emp)
                ml_prob = result["attrition_probability_pct"]
            except Exception:
                ml_prob = None

        st.markdown("---")
        col1, col2, col3 = st.columns([1.2, 1, 1.5])

        with col1:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_score,
                number={"suffix": "/100", "font": {"size": 32, "color": THEME["text_color"]}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": THEME["text_color"]},
                    "bar": {"color": color},
                    "steps": [
                        {"range": [0, 30], "color": "#1a3a2a"},
                        {"range": [30, 60], "color": "#3a2a1a"},
                        {"range": [60, 100], "color": "#3a1a1a"},
                    ],
                },
                title={"text": "Risk Score", "font": {"size": 14}},
            ))
            gauge = dark_fig(gauge)
            gauge.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(gauge, use_container_width=True)

        with col2:
            st.markdown(f"""
            <div style="background:{THEME['card_background']}; border-radius:12px; padding:20px;
                        border-left:5px solid {color}; text-align:center;">
                <div style="font-size:50px;">{emoji}</div>
                <div style="font-size:22px; font-weight:bold; color:{color};">{risk_cat}</div>
                <div style="font-size:14px; color:{THEME['secondary_text']}; margin-top:8px;">
                    Rule-Based Risk Score: <b>{risk_score}/100</b>
                </div>
                {"<div style='font-size:13px; margin-top:4px;'>ML Probability: <b>" + str(ml_prob) + "%</b></div>" if ml_prob else ""}
            </div>
            """, unsafe_allow_html=True)

        with col3:
            factors = []
            if overtime == "Yes":
                factors.append(("OverTime = Yes", "+20 pts", THEME["danger_color"]))
            if job_satisfaction == 1:
                factors.append(("Job Satisfaction = Low", "+15 pts", THEME["danger_color"]))
            if work_life_balance == 1:
                factors.append(("Work-Life Balance = Bad", "+15 pts", THEME["danger_color"]))
            if years_since_promo > 5:
                factors.append((f"No Promotion in {years_since_promo} years", "+10 pts", THEME["warning_color"]))
            if distance > 20:
                factors.append((f"Distance = {distance} km (far)", "+10 pts", THEME["warning_color"]))
            if num_companies > 5:
                factors.append((f"{num_companies} companies worked", "+10 pts", THEME["warning_color"]))
            if age < 30:
                factors.append((f"Age = {age} (young employee)", "+10 pts", THEME["warning_color"]))
            if business_travel == "Travel_Frequently":
                factors.append(("Frequent Business Travel", "+10 pts", THEME["warning_color"]))

            st.markdown("#### Risk Factors Identified")
            if factors:
                for label, pts, clr in factors[:5]:
                    st.markdown(f"""
                    <div style="background:{THEME['card_background']}; border-radius:8px; padding:8px 12px;
                                margin:4px 0; border-left:3px solid {clr}; display:flex; justify-content:space-between;">
                        <span style="color:{THEME['text_color']};">{label}</span>
                        <span style="color:{clr}; font-weight:bold;">{pts}</span>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.success("No significant risk factors detected.")

        # Retention recommendations
        st.markdown("#### Retention Recommendations")
        recs_map = {
            "OverTime = Yes": "Reduce mandatory overtime; introduce comp-off policy",
            "Job Satisfaction = Low": "Schedule 1:1 feedback session; review role fit",
            "Work-Life Balance = Bad": "Allow flexible/remote work arrangements",
            f"No Promotion in {years_since_promo} years": "Review promotion eligibility; set clear advancement criteria",
            f"Distance = {distance} km (far)": "Consider hybrid work to reduce commute burden",
        }
        for label, _, _ in factors[:3]:
            rec = recs_map.get(label, "Monitor engagement; conduct stay interview")
            st.markdown(f"- **{label}**: {rec}")


# ===========================================================================
# PAGE 6 — Insights & Recommendations
# ===========================================================================
elif page == "📋 Insights & Recommendations":
    st.markdown('<div class="section-header">📋 HR Insights & Recommendations</div>', unsafe_allow_html=True)

    # Critical findings
    st.markdown("### Critical Findings")
    findings = insights_gen.get_critical_findings(df)
    for f in findings:
        st.markdown(f'<div class="insight-card">⚠️ {f}</div>', unsafe_allow_html=True)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Cost of Attrition Calculator")
        roi = insights_gen.get_retention_roi(df)
        cost_data = {
            "Metric": ["Total Annual Attrition Cost", "Cost per Attritor",
                       "Estimated Savings (15% improvement)", "Program Investment",
                       "Net ROI"],
            "Value": [
                f"₹{roi['total_annual_attrition_cost_inr']:,.0f}",
                f"₹{roi['cost_per_attritor_inr']:,.0f}",
                f"₹{roi['estimated_savings_inr']:,.0f}",
                f"₹{roi['estimated_program_cost_inr']:,.0f}",
                f"{roi['net_roi_pct']:.0f}%",
            ]
        }
        st.dataframe(pd.DataFrame(cost_data), use_container_width=True, hide_index=True)

    with col2:
        st.markdown("### High-Risk Employees")
        high_risk = df[df["AttritionRiskScore"] > 60][
            ["Department", "JobRole", "Age", "MonthlyIncome", "AttritionRiskScore", "OverTime"]
        ].sort_values("AttritionRiskScore", ascending=False).head(20)
        st.dataframe(high_risk, use_container_width=True, hide_index=True)
        csv = high_risk.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download High-Risk List", csv, "high_risk_employees.csv", "text/csv")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Action Priority Matrix")
        actions = pd.DataFrame({
            "Action": ["OverTime Policy", "Salary Review", "Career Dev",
                       "Flex Work", "Manager Program", "Onboarding",
                       "Recognition", "Benefits Review"],
            "Impact": [9, 8, 8, 7, 6, 7, 5, 6],
            "Effort": [5, 9, 6, 3, 5, 7, 2, 8],
            "Category": ["Policy", "Compensation", "Growth", "WLB",
                         "Culture", "Onboarding", "Culture", "Compensation"]
        })
        color_map = {"Policy": "#ef5350", "Compensation": "#6c63ff",
                     "Growth": "#00e676", "WLB": "#ffa726",
                     "Culture": "#ff6b35", "Onboarding": "#ab47bc"}
        fig = px.scatter(
            actions, x="Effort", y="Impact", text="Action",
            color="Category",
            color_discrete_map=color_map,
            size=[20] * len(actions),
            title="Action Priority Matrix (Impact vs Effort)",
        )
        fig.add_hline(y=6.5, line_dash="dash", line_color="gray", opacity=0.5)
        fig.add_vline(x=5.5, line_dash="dash", line_color="gray", opacity=0.5)
        fig.update_traces(textposition="top center")
        fig = dark_fig(fig)
        fig.update_layout(xaxis_range=[0, 11], yaxis_range=[0, 11], height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Strategic Recommendations")
        recs = insights_gen.get_recommendations(df)
        for rec in recs:
            impact_color = (THEME["success_color"] if rec["impact"] == "High"
                            else THEME["warning_color"])
            st.markdown(f"""
            <div class="rec-card">
                <b>Priority {rec['priority']}: {rec['title']}</b>
                <div style="font-size:12px; color:{THEME['secondary_text']}; margin-top:4px;">
                    {rec['finding']}
                </div>
                <div style="margin-top:6px; font-size:13px;">{rec['action'][:100]}...</div>
                <div style="margin-top:4px;">
                    <span style="color:{impact_color}; font-size:11px; font-weight:bold;">
                        Impact: {rec['impact']} | Effort: {rec['effort']} | {rec['timeline']}
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Implementation Roadmap")
    phases = {
        "0-3 Months": ["OverTime policy rollout", "Flex work pilot for eligible roles",
                       "High-risk employee 1:1 stay interviews"],
        "3-6 Months": ["Compensation benchmarking & salary review", "Promotion cycle reform",
                       "Manager effectiveness training", "360-degree feedback launch"],
        "6-12 Months": ["Full pay band implementation", "Fast-track program for top performers",
                        "ML model deployment in HRMS", "Quarterly attrition prediction reviews"]
    }
    cols = st.columns(3)
    phase_colors = [THEME["success_color"], THEME["warning_color"], THEME["primary_accent"]]
    for col, (phase, items), color in zip(cols, phases.items(), phase_colors):
        with col:
            st.markdown(f"""
            <div style="background:{THEME['card_background']}; border-radius:12px; padding:15px;
                        border-top:4px solid {color};">
                <div style="font-weight:bold; color:{color}; margin-bottom:10px;">📅 {phase}</div>
                {"".join(f'<div style="margin:6px 0; font-size:13px;">✓ {item}</div>' for item in items)}
            </div>
            """, unsafe_allow_html=True)
