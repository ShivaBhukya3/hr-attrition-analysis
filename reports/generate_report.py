"""
Generate a standalone professional HTML attrition report.
Run: python reports/generate_report.py
"""

import base64
import io
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.attrition_analyzer import AttritionAnalyzer
from src.data_cleaner import DataCleaner
from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.insights_generator import InsightsGenerator


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def make_charts(df: pd.DataFrame, analyzer: AttritionAnalyzer) -> dict:
    plt.style.use("dark_background")
    figs = {}

    # 1. Attrition donut
    fig, ax = plt.subplots(figsize=(5, 4), facecolor="#1a1a2e")
    yes = (df["AttritionFlag"] == 1).sum()
    no = (df["AttritionFlag"] == 0).sum()
    ax.pie([no, yes], labels=["Retained", "Left"],
           colors=["#00e676", "#ef5350"], autopct="%1.1f%%",
           startangle=90, wedgeprops=dict(edgecolor="#1a1a2e", linewidth=2))
    ax.set_title("Attrition Split", color="white", fontsize=13, fontweight="bold")
    figs["donut"] = fig_to_b64(fig)
    plt.close(fig)

    # 2. Attrition by Department
    dept_df = analyzer.attrition_by_department(df)
    fig, ax = plt.subplots(figsize=(6, 4), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    colors = ["#ef5350", "#ff7043", "#ffa726"]
    bars = ax.bar(dept_df["Department"], dept_df["AttritionRate_pct"],
                  color=colors, edgecolor="#0a0a1a")
    ax.axhline(15, color="#6c63ff", linestyle="--", linewidth=1.5, label="Benchmark 15%")
    for bar, val in zip(bars, dept_df["AttritionRate_pct"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f"{val:.1f}%", ha="center", color="white", fontweight="bold")
    ax.set_title("Attrition by Department", color="white", fontsize=12, fontweight="bold")
    ax.set_ylabel("Attrition Rate (%)", color="white")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")
    ax.legend(facecolor="#1a1a2e", edgecolor="#333", labelcolor="white")
    figs["dept"] = fig_to_b64(fig)
    plt.close(fig)

    # 3. Key drivers bar
    drivers = analyzer.key_drivers_analysis(df).head(10)
    fig, ax = plt.subplots(figsize=(7, 5), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    colors = ["#ef5350" if d == "Increases Attrition" else "#00e676"
              for d in drivers["Direction"]]
    ax.barh(drivers["Feature"], drivers["AbsCorrelation"], color=colors, edgecolor="#0a0a1a")
    ax.set_title("Top 10 Attrition Drivers", color="white", fontsize=12, fontweight="bold")
    ax.set_xlabel("|Correlation|", color="white")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")
    figs["drivers"] = fig_to_b64(fig)
    plt.close(fig)

    # 4. OverTime impact
    ot_stats = analyzer.attrition_by_overtime(df)
    fig, ax = plt.subplots(figsize=(5, 4), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    ax.bar(["No Overtime", "Works Overtime"],
           [ot_stats["overtime_no_attrition_pct"], ot_stats["overtime_yes_attrition_pct"]],
           color=["#00e676", "#ef5350"], edgecolor="#0a0a1a", width=0.4)
    ax.axhline(15, color="#ffa726", linestyle="--", linewidth=1.5)
    ax.set_title("OverTime vs Attrition", color="white", fontsize=12, fontweight="bold")
    ax.set_ylabel("Attrition Rate (%)", color="white")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")
    figs["overtime"] = fig_to_b64(fig)
    plt.close(fig)

    # 5. Job satisfaction vs attrition
    sat_df = analyzer.attrition_by_satisfaction(df)
    fig, ax = plt.subplots(figsize=(6, 4), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    ax.bar(sat_df["SatisfactionLabel"], sat_df["AttritionRate_pct"],
           color=["#ef5350", "#ff7043", "#ffa726", "#00e676"], edgecolor="#0a0a1a")
    ax.set_title("Job Satisfaction vs Attrition", color="white", fontsize=12, fontweight="bold")
    ax.set_ylabel("Attrition Rate (%)", color="white")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")
    figs["satisfaction"] = fig_to_b64(fig)
    plt.close(fig)

    # 6. Income distribution
    fig, ax = plt.subplots(figsize=(7, 4), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    for val, color, label in [(0, "#00e676", "Retained"), (1, "#ef5350", "Left")]:
        subset = df[df["AttritionFlag"] == val]["MonthlyIncome"]
        ax.hist(subset, bins=30, alpha=0.7, color=color, label=label, edgecolor="#0a0a1a")
    ax.set_title("Monthly Income Distribution by Attrition", color="white",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Monthly Income (INR)", color="white")
    ax.set_ylabel("Count", color="white")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")
    ax.legend(facecolor="#1a1a2e", edgecolor="#333", labelcolor="white")
    figs["income"] = fig_to_b64(fig)
    plt.close(fig)

    return figs


def generate_html_report(output_path: str = "reports/hr_attrition_report.html"):
    loader = DataLoader()
    raw = loader.load_raw_data()
    cleaned = DataCleaner().run_pipeline(raw.copy())
    featured = FeatureEngineer().run_pipeline(cleaned.copy())
    analyzer = AttritionAnalyzer()
    gen = InsightsGenerator()

    kpis = gen.get_executive_kpis(featured)
    findings = gen.get_critical_findings(featured)
    recs = gen.get_recommendations(featured)
    dept_df = analyzer.attrition_by_department(featured)
    roi = gen.get_retention_roi(featured)
    figs = make_charts(featured, analyzer)

    today = datetime.now().strftime("%B %d, %Y")

    dept_rows = "".join(
        f"<tr><td>{r['Department']}</td><td>{r['Total']:,}</td>"
        f"<td>{r['Attritors']:,}</td><td>{r['AttritionRate_pct']:.1f}%</td></tr>"
        for _, r in dept_df.iterrows()
    )
    findings_html = "".join(f"<li>{f}</li>" for f in findings)
    recs_html = "".join(
        f"<div class='rec'><span class='rec-num'>{r['priority']}</span>"
        f"<div><strong>{r['title']}</strong><br>"
        f"<small>{r['action']}</small><br>"
        f"<span class='tag'>{r['timeline']}</span>"
        f"<span class='tag'>{r['impact']} Impact</span></div></div>"
        for r in recs
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>HR Attrition Report — {kpis['company']}</title>
<style>
  :root {{
    --primary: #1a237e;
    --accent:  #3f51b5;
    --light:   #e8eaf6;
    --danger:  #c62828;
    --success: #2e7d32;
    --warn:    #e65100;
    --text:    #212121;
    --subtext: #616161;
    --border:  #bdbdbd;
    --bg:      #fafafa;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background: var(--bg);
          color: var(--text); font-size: 14px; }}
  .header {{ background: linear-gradient(135deg, var(--primary), var(--accent));
             color: white; padding: 30px 40px; }}
  .header h1 {{ font-size: 26px; margin-bottom: 6px; }}
  .header p  {{ font-size: 13px; opacity: 0.85; }}
  .container {{ max-width: 1100px; margin: 0 auto; padding: 30px 20px; }}
  .section {{ margin-bottom: 35px; }}
  .section h2 {{ font-size: 18px; color: var(--primary); border-bottom: 2px solid var(--accent);
                 padding-bottom: 8px; margin-bottom: 15px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 15px; }}
  .kpi-card {{ background: white; border-radius: 8px; padding: 16px 20px;
               border-left: 5px solid var(--accent);
               box-shadow: 0 2px 8px rgba(0,0,0,.08); }}
  .kpi-label {{ font-size: 12px; color: var(--subtext); text-transform: uppercase;
                letter-spacing: .5px; }}
  .kpi-value {{ font-size: 24px; font-weight: 700; color: var(--primary); margin-top: 4px; }}
  .kpi-sub   {{ font-size: 11px; color: var(--subtext); margin-top: 2px; }}
  .chart-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  .chart-box  {{ background: white; border-radius: 8px; padding: 12px;
                 box-shadow: 0 2px 8px rgba(0,0,0,.08); text-align: center; }}
  .chart-box img {{ max-width: 100%; border-radius: 6px; }}
  table {{ width: 100%; border-collapse: collapse; background: white;
           border-radius: 8px; overflow: hidden;
           box-shadow: 0 2px 8px rgba(0,0,0,.08); }}
  th {{ background: var(--accent); color: white; padding: 11px 14px;
        font-size: 13px; text-align: left; }}
  td {{ padding: 10px 14px; border-bottom: 1px solid var(--border); font-size: 13px; }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: var(--light); }}
  .findings {{ background: white; border-radius: 8px; padding: 20px 24px;
               box-shadow: 0 2px 8px rgba(0,0,0,.08); }}
  .findings li {{ padding: 8px 0; border-bottom: 1px solid #eee;
                  line-height: 1.5; }}
  .findings li:last-child {{ border-bottom: none; }}
  .rec {{ display: flex; align-items: flex-start; gap: 14px; padding: 14px 0;
          border-bottom: 1px solid #eee; }}
  .rec:last-child {{ border-bottom: none; }}
  .rec-num {{ background: var(--accent); color: white; border-radius: 50%;
              width: 28px; height: 28px; display: flex; align-items: center;
              justify-content: center; font-weight: bold; flex-shrink: 0; font-size: 13px; }}
  .rec-wrap {{ background: white; border-radius: 8px; padding: 16px 20px;
               box-shadow: 0 2px 8px rgba(0,0,0,.08); }}
  .tag {{ display: inline-block; background: var(--light); color: var(--primary);
          border-radius: 4px; padding: 2px 8px; font-size: 11px; margin: 4px 4px 0 0; }}
  .footer {{ background: var(--primary); color: white; text-align: center;
             padding: 20px; font-size: 12px; margin-top: 40px; }}
  @media print {{
    .header {{ -webkit-print-color-adjust: exact; }}
    th {{ -webkit-print-color-adjust: exact; }}
  }}
</style>
</head>
<body>

<div class="header">
  <h1>👥 HR Analytics — Employee Attrition Report</h1>
  <p>{kpis['company']} &nbsp;|&nbsp; Report Generated: {today}</p>
  <p style="margin-top:6px; font-size:12px; opacity:.7;">
    Data-Driven Workforce Intelligence for Strategic HR Decision Making
  </p>
</div>

<div class="container">

  <!-- KPIs -->
  <div class="section">
    <h2>📊 Executive Summary</h2>
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Total Employees</div>
        <div class="kpi-value">{kpis['total_employees']:,}</div>
      </div>
      <div class="kpi-card" style="border-left-color:var(--danger);">
        <div class="kpi-label">Attritors</div>
        <div class="kpi-value" style="color:var(--danger);">{kpis['attritors']:,}</div>
        <div class="kpi-sub">Employees who left</div>
      </div>
      <div class="kpi-card" style="border-left-color:{'var(--danger)' if kpis['attrition_rate_pct'] > 15 else 'var(--success)'};">
        <div class="kpi-label">Attrition Rate</div>
        <div class="kpi-value">{kpis['attrition_rate_pct']}%</div>
        <div class="kpi-sub">Industry benchmark: {kpis['industry_benchmark_pct']}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Avg Monthly Income</div>
        <div class="kpi-value">₹{kpis['avg_monthly_income_inr']:,.0f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Total Attrition Cost</div>
        <div class="kpi-value" style="color:var(--danger);">₹{kpis['total_attrition_cost_inr']/100000:.1f}L</div>
        <div class="kpi-sub">Annual replacement cost estimate</div>
      </div>
      <div class="kpi-card" style="border-left-color:var(--warn);">
        <div class="kpi-label">Projected Attrition (6M)</div>
        <div class="kpi-value" style="color:var(--warn);">{kpis['projected_attrition_6m']}</div>
        <div class="kpi-sub">employees at risk of leaving</div>
      </div>
    </div>
  </div>

  <!-- Charts -->
  <div class="section">
    <h2>📈 Key Visualizations</h2>
    <div class="chart-grid">
      <div class="chart-box">
        <img src="data:image/png;base64,{figs['donut']}" alt="Attrition Split">
      </div>
      <div class="chart-box">
        <img src="data:image/png;base64,{figs['dept']}" alt="Dept Attrition">
      </div>
      <div class="chart-box">
        <img src="data:image/png;base64,{figs['overtime']}" alt="OverTime">
      </div>
      <div class="chart-box">
        <img src="data:image/png;base64,{figs['satisfaction']}" alt="Satisfaction">
      </div>
      <div class="chart-box">
        <img src="data:image/png;base64,{figs['drivers']}" alt="Drivers">
      </div>
      <div class="chart-box">
        <img src="data:image/png;base64,{figs['income']}" alt="Income">
      </div>
    </div>
  </div>

  <!-- Dept table -->
  <div class="section">
    <h2>🏢 Attrition by Department</h2>
    <table>
      <tr><th>Department</th><th>Total</th><th>Attritors</th><th>Attrition Rate</th></tr>
      {dept_rows}
    </table>
  </div>

  <!-- Findings -->
  <div class="section">
    <h2>🔍 Critical Findings</h2>
    <div class="findings">
      <ul style="list-style:none; padding:0;">{findings_html}</ul>
    </div>
  </div>

  <!-- Recommendations -->
  <div class="section">
    <h2>💡 Strategic Recommendations</h2>
    <div class="rec-wrap">{recs_html}</div>
  </div>

</div>

<div class="footer">
  <p>{kpis['company']} — HR Analytics Report | Generated on {today}</p>
  <p style="margin-top:4px; opacity:.7;">Confidential — For Internal HR Use Only</p>
</div>

</body>
</html>"""

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML report saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    generate_html_report()
