"""
HR Attrition Dataset Generator
Generates a realistic IBM-style HR Analytics dataset with ~1470 rows
and ~16% attrition rate with logical feature correlations.
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
N = 1470


def generate_hr_dataset() -> pd.DataFrame:
    # --- Base demographics ---
    age = np.random.normal(36, 9, N).clip(18, 65).astype(int)
    gender = np.random.choice(["Male", "Female"], N, p=[0.60, 0.40])
    marital_status = np.random.choice(
        ["Single", "Married", "Divorced"], N, p=[0.32, 0.52, 0.16]
    )
    education = np.random.choice([1, 2, 3, 4, 5], N, p=[0.10, 0.19, 0.38, 0.27, 0.06])
    education_field = np.random.choice(
        ["Life Sciences", "Medical", "Marketing", "Technical Degree",
         "Human Resources", "Other"],
        N, p=[0.41, 0.20, 0.14, 0.13, 0.07, 0.05],
    )

    # --- Department & Job Role ---
    department = np.random.choice(
        ["Sales", "Research & Development", "Human Resources"],
        N, p=[0.30, 0.63, 0.07],
    )

    role_map = {
        "Sales": np.random.choice(
            ["Sales Executive", "Sales Representative", "Manager"],
            N, p=[0.60, 0.30, 0.10],
        ),
        "Research & Development": np.random.choice(
            ["Research Scientist", "Laboratory Technician", "Manufacturing Director",
             "Healthcare Representative", "Manager", "Research Director"],
            N, p=[0.24, 0.24, 0.15, 0.18, 0.12, 0.07],
        ),
        "Human Resources": np.random.choice(
            ["Human Resources", "Manager"],
            N, p=[0.85, 0.15],
        ),
    }
    job_role = np.array([role_map[d][i] for i, d in enumerate(department)])

    # --- Job level (correlated with age & total working years) ---
    job_level_probs = np.zeros((N, 5))
    for i, a in enumerate(age):
        if a < 28:
            job_level_probs[i] = [0.55, 0.30, 0.10, 0.04, 0.01]
        elif a < 36:
            job_level_probs[i] = [0.20, 0.40, 0.28, 0.10, 0.02]
        elif a < 46:
            job_level_probs[i] = [0.08, 0.22, 0.35, 0.25, 0.10]
        elif a < 55:
            job_level_probs[i] = [0.03, 0.12, 0.28, 0.35, 0.22]
        else:
            job_level_probs[i] = [0.02, 0.08, 0.22, 0.38, 0.30]
    job_level = np.array([np.random.choice([1, 2, 3, 4, 5], p=p) for p in job_level_probs])

    # --- Work experience ---
    total_working_years = np.clip(
        (age - 22 + np.random.normal(0, 3, N)).astype(int), 0, 40
    )
    years_at_company = np.clip(
        np.random.exponential(6, N).astype(int), 0, total_working_years
    )
    years_at_company = np.minimum(years_at_company, total_working_years)
    years_in_current_role = np.clip(
        np.random.exponential(3.5, N).astype(int), 0, years_at_company
    )
    years_since_last_promotion = np.clip(
        np.random.exponential(2, N).astype(int), 0, years_at_company
    )
    years_with_curr_manager = np.clip(
        np.random.exponential(3, N).astype(int), 0, years_at_company
    )
    num_companies_worked = np.clip(
        np.random.poisson(2.5, N), 0, 9
    )

    # --- Compensation (INR, correlated with job level) ---
    base_salary = {1: 18000, 2: 35000, 3: 65000, 4: 110000, 5: 165000}
    monthly_income = np.array([
        int(np.clip(
            np.random.normal(base_salary[jl], base_salary[jl] * 0.20), 10000, 200000
        ))
        for jl in job_level
    ])
    monthly_rate = np.random.randint(5000, 27000, N)
    daily_rate = np.random.randint(100, 1500, N)
    hourly_rate = np.random.randint(30, 100, N)
    percent_salary_hike = np.random.randint(11, 26, N)
    stock_option_level = np.random.choice([0, 1, 2, 3], N, p=[0.47, 0.34, 0.13, 0.06])

    # --- Satisfaction & engagement (1-4 scale) ---
    job_satisfaction = np.random.choice([1, 2, 3, 4], N, p=[0.19, 0.20, 0.30, 0.31])
    environment_satisfaction = np.random.choice([1, 2, 3, 4], N, p=[0.20, 0.25, 0.27, 0.28])
    relationship_satisfaction = np.random.choice([1, 2, 3, 4], N, p=[0.16, 0.25, 0.30, 0.29])
    work_life_balance = np.random.choice([1, 2, 3, 4], N, p=[0.05, 0.22, 0.61, 0.12])
    job_involvement = np.random.choice([1, 2, 3, 4], N, p=[0.06, 0.19, 0.53, 0.22])
    performance_rating = np.random.choice([3, 4], N, p=[0.84, 0.16])

    # --- Work conditions ---
    business_travel = np.random.choice(
        ["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
        N, p=[0.19, 0.71, 0.10],
    )
    distance_from_home = np.random.exponential(8, N).clip(1, 29).astype(int)
    training_times_last_year = np.random.choice(
        [0, 1, 2, 3, 4, 5, 6], N, p=[0.06, 0.10, 0.29, 0.28, 0.16, 0.07, 0.04]
    )

    # --- OverTime (correlated with Sales and low satisfaction) ---
    overtime_prob = np.where(
        (department == "Sales") | (job_satisfaction <= 2), 0.38, 0.23
    )
    overtime_arr = np.array([
        np.random.choice(["Yes", "No"], p=[p, 1 - p]) for p in overtime_prob
    ])

    # --- Build attrition probability (realistic correlations) ---
    attrition_score = np.zeros(N)
    attrition_score += np.where(overtime_arr == "Yes", 0.25, 0)
    attrition_score += np.where(job_satisfaction == 1, 0.20, 0)
    attrition_score += np.where(job_satisfaction == 2, 0.08, 0)
    attrition_score += np.where(work_life_balance == 1, 0.18, 0)
    attrition_score += np.where(work_life_balance == 2, 0.06, 0)
    attrition_score += np.where(department == "Sales", 0.08, 0)
    attrition_score += np.where(age < 30, 0.10, 0)
    attrition_score += np.where(marital_status == "Single", 0.07, 0)
    attrition_score += np.where(years_since_last_promotion > 5, 0.08, 0)
    attrition_score += np.where(distance_from_home > 20, 0.06, 0)
    attrition_score += np.where(num_companies_worked > 5, 0.06, 0)
    attrition_score += np.where(business_travel == "Travel_Frequently", 0.07, 0)
    attrition_score += np.where(monthly_income < 25000, 0.10, 0)
    attrition_score += np.where(monthly_income < 15000, 0.08, 0)
    attrition_score += np.where(environment_satisfaction == 1, 0.06, 0)
    attrition_score += np.where(stock_option_level == 0, 0.05, 0)
    attrition_score += np.where(years_at_company < 2, 0.08, 0)
    attrition_score += np.where(job_level == 1, 0.05, 0)
    attrition_score -= np.where(years_at_company > 10, 0.10, 0)
    attrition_score -= np.where(job_satisfaction == 4, 0.08, 0)
    attrition_score -= np.where(work_life_balance == 4, 0.05, 0)
    attrition_score -= np.where(stock_option_level >= 2, 0.06, 0)
    attrition_score -= np.where(monthly_income > 80000, 0.08, 0)

    # Normalize to roughly 16% rate
    attrition_score = attrition_score + 0.05
    attrition_prob = np.clip(attrition_score, 0.01, 0.95)
    # Calibrate to hit ~16%
    scale = 0.16 / attrition_prob.mean()
    attrition_prob = np.clip(attrition_prob * scale, 0.01, 0.95)
    attrition_raw = np.array([
        np.random.choice(["Yes", "No"], p=[p, 1 - p]) for p in attrition_prob
    ])

    # --- Static columns ---
    employee_ids = [f"EMP{str(i+1).zfill(4)}" for i in range(N)]
    employee_count = np.ones(N, dtype=int)
    over18 = np.full(N, "Y")
    standard_hours = np.full(N, 80, dtype=int)

    df = pd.DataFrame({
        "EmployeeID": employee_ids,
        "Age": age,
        "Gender": gender,
        "MaritalStatus": marital_status,
        "Education": education,
        "EducationField": education_field,
        "NumCompaniesWorked": num_companies_worked,
        "TotalWorkingYears": total_working_years,
        "Department": department,
        "JobRole": job_role,
        "JobLevel": job_level,
        "JobInvolvement": job_involvement,
        "JobSatisfaction": job_satisfaction,
        "MonthlyIncome": monthly_income,
        "MonthlyRate": monthly_rate,
        "DailyRate": daily_rate,
        "HourlyRate": hourly_rate,
        "PercentSalaryHike": percent_salary_hike,
        "StockOptionLevel": stock_option_level,
        "WorkLifeBalance": work_life_balance,
        "OverTime": overtime_arr,
        "BusinessTravel": business_travel,
        "DistanceFromHome": distance_from_home,
        "EnvironmentSatisfaction": environment_satisfaction,
        "RelationshipSatisfaction": relationship_satisfaction,
        "PerformanceRating": performance_rating,
        "TrainingTimesLastYear": training_times_last_year,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_in_current_role,
        "YearsSinceLastPromotion": years_since_last_promotion,
        "YearsWithCurrManager": years_with_curr_manager,
        "Attrition": attrition_raw,
        "EmployeeCount": employee_count,
        "Over18": over18,
        "StandardHours": standard_hours,
    })

    return df


if __name__ == "__main__":
    output_path = Path("data/raw/hr_attrition_data.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_hr_dataset()
    df.to_csv(output_path, index=False)
    attrition_rate = (df["Attrition"] == "Yes").mean()
    print(f"Dataset generated: {len(df):,} rows")
    print(f"Attrition rate: {attrition_rate:.1%}")
    print(f"Attritors: {(df['Attrition'] == 'Yes').sum()}")
    print(f"Saved to: {output_path}")
