"""
Week 4: creates a SIMULATED dataset for attrition prediction.
Why a new dataset? In the Week 1 data, exits were assigned at random, so there is
nothing to predict. Here each person's chance of leaving depends on stated factors
plus randomness. The model never sees these probabilities.
Run: python 5_generate_model_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
n = 2000
level = rng.choice(["Junior", "Mid", "Senior"], n, p=[.5, .35, .15])
tenure = np.round(np.clip(rng.gamma(2.0, 1.8, n), .1, 15), 1)       # years at snapshot date
df = pd.DataFrame({
    "Employee_ID": [f"M{i:05d}" for i in range(1, n + 1)],
    "Department": rng.choice(["Human Resources", "Finance", "IT", "Sales", "Marketing", "Operations"], n),
    "Job_Level": level,
    "Tenure_Years": tenure,
    "Salary_Ratio": np.round(np.clip(rng.normal(1, .15, n), .6, 1.4), 2),  # pay / level median
    "Performance_Rating": rng.choice([1, 2, 3, 4, 5], n, p=[.05, .12, .43, .30, .10]),
    "Training_Hours": rng.integers(0, 81, n),
    "Job_Satisfaction": rng.choice([1, 2, 3, 4, 5], n, p=[.08, .17, .35, .28, .12]),
    "Overtime": rng.choice(["Yes", "No"], n, p=[.28, .72]),
    "Years_Since_Promotion": np.round(rng.uniform(0, 1, n) * np.minimum(tenure, 7), 1),
    "Commute_km": np.round(np.clip(rng.gamma(2.2, 6, n), 1, 60), 0),
})

# Hidden rule used only to create the outcome (log-odds of leaving within 12 months)
score = (-2.1
         - 0.65 * (df["Job_Satisfaction"] - 3)
         + 1.10 * (df["Overtime"] == "Yes")
         - 3.0 * (df["Salary_Ratio"] - 1)
         - 0.18 * (df["Tenure_Years"] - 3)
         + 0.22 * (df["Years_Since_Promotion"] - 1.5)
         + 0.025 * (df["Commute_km"] - 13)
         + 0.35 * (df["Job_Level"] == "Junior"))
probability = 1 / (1 + np.exp(-score))
df["Left_Within_12_Months"] = (rng.random(n) < probability).astype(int)

# Add some missing values, as real HR systems have
for col, frac in {"Job_Satisfaction": .04, "Training_Hours": .03, "Commute_km": .03}.items():
    df.loc[rng.choice(n, int(n * frac), replace=False), col] = np.nan

df.to_csv("hr_attrition_model_data.csv", index=False)
print(df.shape, "| attrition rate:", round(df["Left_Within_12_Months"].mean() * 100, 2), "%")
