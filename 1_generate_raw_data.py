"""
Creates a SIMULATED (not real) HR dataset with deliberate data-quality problems,
so that there is something realistic to clean. A fixed seed makes it reproducible.
Run:  python 1_generate_raw_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)      # same seed = same data on every run
N = 500                              # number of unique employees

# Each job title belongs to exactly one department
JOBS = {
    "Human Resources": ["HR Executive", "Recruiter"],
    "Finance":         ["Accountant", "Financial Analyst"],
    "IT":              ["Software Engineer", "System Administrator"],
    "Sales":           ["Sales Executive", "Account Manager"],
    "Marketing":       ["Marketing Executive", "Content Specialist"],
    "Operations":      ["Operations Executive", "Supply Chain Analyst"],
}
# Annual salary range (INR) for each job level
PAY = {"Junior": (300000, 600000), "Mid": (600000, 1200000), "Senior": (1200000, 2500000)}
TODAY = pd.Timestamp("2026-11-30")

rows = []
for i in range(1, N + 1):
    dept = str(rng.choice(list(JOBS)))
    level = str(rng.choice(list(PAY), p=[0.5, 0.35, 0.15]))
    age = int(rng.integers(*{"Junior": (21, 30), "Mid": (27, 41), "Senior": (35, 58)}[level]))
    max_days = min((age - 20) * 365, 3600)             # nobody joins before about age 20
    join = TODAY - pd.Timedelta(days=int(rng.integers(60, max(max_days, 61) + 1)))
    exited = rng.random() < 0.16
    exit_date = (join + pd.Timedelta(days=int(rng.integers(30, (TODAY - join).days + 1)))
                 if exited else pd.NaT)
    rows.append({
        "Employee_ID": f"EMP{i:04d}",
        "Gender": str(rng.choice(["Male", "Female"], p=[0.57, 0.43])),
        "Age": age,
        "Department": dept,
        "Job_Title": str(rng.choice(JOBS[dept])),
        "Job_Level": level,
        "City": str(rng.choice(["Delhi", "Gurugram", "Noida", "Faridabad"], p=[.45, .25, .22, .08])),
        "Date_of_Joining": join,
        "Annual_Salary_INR": int(round(int(rng.integers(*PAY[level])), -3)),
        "Performance_Rating": int(rng.choice([1, 2, 3, 4, 5], p=[.05, .12, .43, .30, .10])),
        "Training_Hours": int(rng.integers(0, 81)),
        "Employment_Status": "Exited" if exited else "Active",
        "Date_of_Exit": exit_date,
    })
df = pd.DataFrame(rows).astype(object)

# ---------------- Deliberately damage the data ----------------
def pick(frac):
    """Return a random set of row numbers."""
    return rng.choice(N, size=int(N * frac), replace=False)

# 1. Inconsistent category spellings
variants = {
    "Department": {"Human Resources": ["HR", "human resources", "H.R."], "Finance": ["finance", "Fin"],
                   "IT": ["it", "Information Technology"], "Sales": ["SALES", "sales "],
                   "Marketing": ["Mktg", "marketing"], "Operations": ["Ops", "OPERATIONS"]},
    "Gender": {"Male": ["M", "male", "MALE "], "Female": ["F", "female", " Female"]},
    "City": {"Delhi": ["delhi", "New Delhi", "DELHI "], "Gurugram": ["Gurgaon", "gurugram"],
             "Noida": ["NOIDA", "noida "], "Faridabad": ["faridabad"]},
}
for col, mapping in variants.items():
    for r in pick(0.15):
        df.at[r, col] = str(rng.choice(mapping[df.at[r, col]]))

# 2. Mixed date formats (all are day-first, so none is ambiguous)
formats = ["%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d %b %Y"]
for col in ["Date_of_Joining", "Date_of_Exit"]:
    df[col] = [d.strftime(str(rng.choice(formats))) if pd.notna(d) else None for d in df[col]]

# 3. Salary typed as text, plus impossible values
for r in pick(0.12):
    df.at[r, "Annual_Salary_INR"] = f"₹{int(df.at[r, 'Annual_Salary_INR']):,}"
bad = pick(0.02)
for k, r in enumerate(bad):
    n = int(str(df.at[r, "Annual_Salary_INR"]).replace("₹", "").replace(",", ""))
    df.at[r, "Annual_Salary_INR"] = n * 100 if k % 2 == 0 else -n

# 4. Impossible ages, ratings and training hours
for r in pick(0.016): df.at[r, "Age"] = int(rng.choice([5, 12, 150, 199]))
for r in pick(0.016): df.at[r, "Performance_Rating"] = int(rng.choice([0, 7, 9]))
for r in pick(0.012): df.at[r, "Training_Hours"] = int(rng.choice([-10, 999]))

# 5. Exit date earlier than joining date (logic error)
exited_rows = df.index[df["Date_of_Exit"].notna()]
for r in rng.choice(exited_rows, size=5, replace=False):
    df.at[r, "Date_of_Exit"] = "2010-01-15"

# 6. Missing values
for col, frac in {"Age": .05, "Gender": .03, "Department": .04, "City": .02,
                  "Annual_Salary_INR": .05, "Performance_Rating": .07, "Training_Hours": .04}.items():
    for r in pick(frac):
        df.at[r, col] = None

# 7. Duplicate rows (exact copies), then shuffle
dups = df.iloc[pick(0.04)]
df = pd.concat([df, dups]).sample(frac=1, random_state=7).reset_index(drop=True)

df.to_csv("hr_raw_data.csv", index=False)
print("Saved hr_raw_data.csv:", df.shape)
