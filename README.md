# 👥 HR Analytics — Employee Attrition Analysis & Workforce Intelligence Dashboard

> **Interview-ready | Portfolio-grade | Production-deployable**
> 
> *TechCorp Solutions Pvt. Ltd. — People Analytics Team*

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?logo=streamlit)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-006600)](https://xgboost.readthedocs.io)
[![Plotly](https://img.shields.io/badge/Plotly-5.14%2B-3F4F75?logo=plotly)](https://plotly.com)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🏢 Business Problem

Employee attrition costs organizations **50%–200% of an employee's annual salary** in recruitment, onboarding, and lost productivity. For a 1,470-employee company with 16% attrition, this translates to **₹2–5 crores in annual replacement costs**.

This project builds a complete, production-ready HR Analytics system that:
- **Identifies** the root causes and key drivers of employee turnover
- **Predicts** which employees are at high risk of leaving (6–12 months ahead)
- **Quantifies** the financial cost of attrition and ROI of retention programs
- **Recommends** 5 prioritized, data-backed retention interventions

---

## 🎯 Project Objectives

1. Analyze attrition patterns across departments, job roles, age groups, and satisfaction levels
2. Engineer meaningful features (risk scores, engagement scores, tenure bands)
3. Build and compare 4 ML classifiers (Logistic Regression, Random Forest, XGBoost, Decision Tree)
4. Handle class imbalance using SMOTE for improved recall
5. Deploy an interactive 6-page Streamlit dashboard with real-time risk prediction
6. Generate automated executive insights and recommendations

---

## 📊 Dataset Description

**1,470 employees | IBM-style HR Analytics Dataset | ~16% Attrition Rate**

| Column | Type | Description |
|--------|------|-------------|
| EmployeeID | String | Unique identifier (EMP0001 format) |
| Age | Integer | Employee age (18–65) |
| Gender | Categorical | Male / Female |
| MaritalStatus | Categorical | Single / Married / Divorced |
| Education | Integer | 1–5 (Below College to Doctor) |
| EducationField | Categorical | Life Sciences, Medical, Marketing, etc. |
| Department | Categorical | Sales, R&D, Human Resources |
| JobRole | Categorical | 9 distinct roles |
| JobLevel | Integer | 1–5 (Junior to Executive) |
| JobSatisfaction | Integer | 1–4 (Low to Very High) |
| MonthlyIncome | Integer | ₹10,000 – ₹2,00,000 |
| OverTime | Binary | Yes / No (key attrition driver) |
| WorkLifeBalance | Integer | 1–4 (Bad to Best) |
| BusinessTravel | Categorical | Non-Travel / Travel_Rarely / Travel_Frequently |
| YearsAtCompany | Integer | Tenure in years |
| YearsSinceLastPromotion | Integer | Time since last promotion |
| **Attrition** | Binary | **Target: Yes / No (~16% Yes)** |
| *+ 16 more features* | | |

**Engineered Features:**

| Feature | Description |
|---------|-------------|
| OverallSatisfactionScore | Weighted avg: Job(40%) + Env(30%) + Relation(30%) |
| EngagementScore | (JobInvolvement + WLB + JobSatisfaction) / 3 |
| AttritionRiskScore | Rule-based score 0–100 (OverTime, salary, promotion, etc.) |
| TenureBand | New / Early Career / Mid Career / Senior / Veteran |
| IncomeBand | Entry Level / Junior / Mid Level / Senior / Executive |
| CareerGrowthIndex | YearsAtCompany / (YearsSinceLastPromotion + 1) |

---

## 🔍 Key Analyses Performed

| Analysis | Dimension |
|----------|-----------|
| Attrition rate vs benchmark | Overall & by filters |
| Attrition by department | Sales, R&D, HR |
| Attrition by job role | 9 roles compared |
| Age group analysis | <25, 25–34, 35–44, 45–54, 55+ |
| OverTime impact | Yes vs No |
| Satisfaction level analysis | Job, Environment, Relationship |
| Income band analysis | 5 quintile bands |
| Business travel impact | 3 travel categories |
| Career growth stagnation | Promotion gap analysis |
| Key drivers analysis | Top 15 by absolute correlation |

---

## 💡 Key Findings

- **OverTime is the #1 behavioral driver** — overtime workers leave at 2.5× the rate of non-overtime employees
- **Low Job Satisfaction (level 1) employees** are 3–4× more likely to leave vs high-satisfaction employees
- **Employees earning <₹25,000/month** have 2× higher attrition than those earning more
- **Sales department** consistently shows the highest attrition rate among all departments
- **Young employees (<30)** have significantly higher attrition — early career engagement is critical
- **Average tenure of leavers is 3–4 years** — attrition peaks in early-to-mid career stages
- **Work-Life Balance = Bad (1)** is the single satisfaction metric with highest attrition correlation

---

## 🤖 ML Model Performance

All models trained on 80/20 stratified split with SMOTE balancing.

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 67% | 24% | 60% | **34%** | 70% |
| Random Forest | 84% | 33% | 12% | 18% | 70% |
| XGBoost | 85% | 36% | 10% | 15% | 60% |
| Decision Tree | 78% | 27% | 31% | 29% | 55% |

> **Best Model: Logistic Regression** (selected by F1-Score — appropriate for imbalanced data)
> 
> Key insight: Tree-based models achieve high accuracy by predicting the majority class. 
> Logistic Regression with SMOTE yields the best balance of precision and recall.

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| **Data Processing** | pandas, numpy, scipy |
| **ML & Modeling** | scikit-learn, XGBoost, imbalanced-learn (SMOTE) |
| **Visualization** | Plotly, matplotlib, seaborn |
| **Dashboard** | Streamlit |
| **Reporting** | Jinja2, HTML/CSS |
| **Notebooks** | Jupyter, nbformat |
| **Config** | PyYAML |
| **Testing** | pytest |
| **Serialization** | joblib |

---

## 📁 Project Structure

```
hr-attrition-analysis/
├── config/
│   └── config.yaml               # All config (paths, params, theme)
├── data/
│   ├── raw/
│   │   └── hr_attrition_data.csv # 1,470-row generated dataset
│   ├── processed/
│   │   ├── cleaned_data.csv
│   │   └── featured_data.csv
│   └── generate_data.py          # Data generation script
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # DataLoader class
│   ├── data_cleaner.py           # DataCleaner class
│   ├── feature_engineering.py    # FeatureEngineer class
│   ├── attrition_analyzer.py     # AttritionAnalyzer class
│   ├── predictive_model.py       # AttritionPredictor class
│   └── insights_generator.py     # InsightsGenerator class
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_attrition_analysis.ipynb
│   ├── 03_department_analysis.ipynb
│   ├── 04_predictive_modeling.ipynb
│   ├── 05_business_insights.ipynb
│   └── build_notebooks.py        # Notebook builder script
├── dashboard/
│   └── app.py                    # Streamlit multi-page dashboard
├── reports/
│   ├── generate_report.py
│   └── hr_attrition_report.html  # Standalone HTML report
├── models/
│   └── attrition_model.pkl       # Saved best model
├── visuals/
│   └── *.png                     # All saved chart images
├── tests/
│   └── test_data_cleaner.py      # pytest unit tests
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 How to Run

### 1. Clone & Setup Environment

```bash
git clone <your-repo-url>
cd hr-attrition-analysis
pip install -r requirements.txt
```

### 2. Generate Dataset

```bash
python data/generate_data.py
```

### 3. Run Data Pipeline

```bash
python src/data_cleaner.py       # Clean data
python src/feature_engineering.py # Engineer features
python src/predictive_model.py    # Train & save model
```

### 4. Generate Notebooks

```bash
python notebooks/build_notebooks.py
jupyter notebook
```

### 5. Launch Dashboard

```bash
streamlit run dashboard/app.py
```

Dashboard opens at: `http://localhost:8501`

### 6. Generate HTML Report

```bash
python reports/generate_report.py
# Opens: reports/hr_attrition_report.html
```

### 7. Run Tests

```bash
pytest tests/ -v
```

---

## 📈 Dashboard Pages

| Page | Description |
|------|-------------|
| 📊 Executive Summary | 6 KPI cards, gauge chart, donut, trend line, dept & role charts |
| 👥 Employee Demographics | Age distribution, gender split, marital status, education field |
| 💼 Job & Performance | Satisfaction, WLB, OverTime impact, job level, training analysis |
| 💰 Compensation Analysis | Income distribution, salary bands, stock options, dept comparison |
| 🔮 Risk Predictor | Input form → real-time risk score gauge + top risk factors + recommendations |
| 📋 Insights & Recommendations | Auto-generated findings, cost calculator, priority matrix, roadmap |

---

## 💼 Business Recommendations

| Priority | Initiative | Impact | Timeline |
|----------|-----------|--------|----------|
| 1 | OverTime Management Policy | High | 0–3 months |
| 2 | Entry-Level Compensation Review | High | 3–6 months |
| 3 | Accelerated Promotion Cycles | High | 3–6 months |
| 4 | Flexible Work Arrangements | High | 0–3 months |
| 5 | Manager Effectiveness Program | Medium | 3–6 months |

**Estimated Annual Savings from Recommendations: ₹15–25 Lakhs**

---

## 🔮 Future Enhancements

- [ ] SHAP values for per-employee explainability
- [ ] Hyperparameter tuning with Optuna/GridSearch
- [ ] Time-series attrition trend forecasting
- [ ] Integration with HRMS systems (SAP SuccessFactors API)
- [ ] Monthly automated report emails via SMTP
- [ ] Docker containerization for deployment
- [ ] A/B testing framework for retention interventions
- [ ] Employee sentiment analysis from exit interview text

---

## 👤 Author & Contact

**Data Analyst Portfolio Project**

- Email: bhukyashiva086@gmail.com
- Project: HR Analytics — Employee Attrition Analysis

---

## 📄 License

MIT License — free to use for learning and portfolio purposes.

---

*Built with ❤️ using Python, Streamlit, and scikit-learn*
