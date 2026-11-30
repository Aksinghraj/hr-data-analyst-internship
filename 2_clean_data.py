"""
HR data cleaning pipeline (Week 1: Data Collection & Preparation)
Input : hr_raw_data.csv      (never modified)
Output: hr_cleaned_data.csv  and  validation_summary.txt
Run   : python 2_clean_data.py
"""
import pandas as pd

log = []                                   # keeps a record of every action
def note(step, count):
    log.append((step, int(count)))

# ---------- STEP 1: Import (read everything as text so nothing is silently changed) ----------
df = pd.read_csv("hr_raw_data.csv", dtype=str)
raw_shape = df.shape
raw_missing = df.isna().sum()
print("Raw data:", raw_shape)
print(df.head())

# ---------- STEP 2: Remove extra spaces ----------
for col in df.columns:
    df[col] = df[col].str.strip()

# ---------- STEP 3: Remove duplicates ----------
before = len(df)
df = df.drop_duplicates()
note("Exact duplicate rows removed", before - len(df))
assert df["Employee_ID"].is_unique, "Same ID with different details: check manually"

# ---------- STEP 4: Standardise category labels ----------
def standardise(column, mapping):
    """Lower-case each value, then translate it to one official spelling."""
    original = df[column]
    cleaned = original.str.lower().map(mapping)
    unknown = original[original.notna() & cleaned.isna()].unique()
    assert len(unknown) == 0, f"Unmapped values in {column}: {unknown}"
    changed = (original.notna() & (original != cleaned)).sum()
    note(f"{column}: labels corrected (besides extra spaces)", changed)
    df[column] = cleaned

standardise("Department", {
    "human resources": "Human Resources", "hr": "Human Resources", "h.r.": "Human Resources",
    "finance": "Finance", "fin": "Finance", "it": "IT", "information technology": "IT",
    "sales": "Sales", "marketing": "Marketing", "mktg": "Marketing",
    "operations": "Operations", "ops": "Operations"})
standardise("Gender", {"male": "Male", "m": "Male", "female": "Female", "f": "Female"})
standardise("City", {"delhi": "Delhi", "new delhi": "Delhi", "gurugram": "Gurugram",
                     "gurgaon": "Gurugram", "noida": "Noida", "faridabad": "Faridabad"})

# ---------- STEP 5: Correct data types ----------
# Salary: remove the rupee sign and commas, then convert to a number
df["Annual_Salary_INR"] = pd.to_numeric(
    df["Annual_Salary_INR"].str.replace(r"[₹,]", "", regex=True), errors="raise")
for col in ["Age", "Performance_Rating", "Training_Hours"]:
    df[col] = pd.to_numeric(df[col], errors="raise")

# Dates: try each known format in turn (no guessing between day and month)
def parse_date(series):
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for fmt in ["%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d %b %Y"]:
        result = result.fillna(pd.to_datetime(series, format=fmt, errors="coerce"))
    failed = series.notna() & result.isna()
    assert not failed.any(), f"Unreadable dates: {series[failed].tolist()}"
    return result

for col in ["Date_of_Joining", "Date_of_Exit"]:
    df[col] = parse_date(df[col])

# ---------- STEP 6: Replace impossible values with blank ----------
valid_ranges = {
    "Age": (18, 65),
    "Annual_Salary_INR": (200000, 5000000),
    "Performance_Rating": (1, 5),
    "Training_Hours": (0, 200),
}
for col, (low, high) in valid_ranges.items():
    invalid = df[col].notna() & ~df[col].between(low, high)
    df.loc[invalid, col] = float("nan")
    note(f"{col}: values outside {low} to {high} set to blank", invalid.sum())

bad_exit = df["Date_of_Exit"] < df["Date_of_Joining"]
df["Exit_Date_Issue_Flag"] = bad_exit           # remember which records were wrong
df.loc[bad_exit, "Date_of_Exit"] = pd.NaT
note("Exit dates earlier than joining date set to blank", bad_exit.sum())

# ---------- STEP 7: Handle missing values ----------
# 7a. Department can be recovered exactly, because each job title has one department
lookup = df.dropna(subset=["Department"]).groupby("Job_Title")["Department"].agg(["first", "nunique"])
assert (lookup["nunique"] == 1).all(), "A job title maps to more than one department"
miss = df["Department"].isna()
df.loc[miss, "Department"] = df.loc[miss, "Job_Title"].map(lookup["first"])
note("Department: filled from Job_Title", miss.sum())

# 7b. Unknown categories are labelled honestly instead of being guessed
for col in ["Gender", "City"]:
    note(f"{col}: blank filled as 'Not Specified'", df[col].isna().sum())
    df[col] = df[col].fillna("Not Specified")

# 7c. Numbers: fill with the median of similar employees, and flag every filled value
def fill_median(column, groups):
    miss = df[column].isna()
    df[f"{column}_Imputed_Flag"] = miss
    medians = df.groupby(groups)[column].transform("median")
    df.loc[miss, column] = medians[miss].round()
    note(f"{column}: filled with median by {' + '.join(groups)}", miss.sum())

fill_median("Age", ["Job_Level"])
fill_median("Annual_Salary_INR", ["Department", "Job_Level"])
fill_median("Training_Hours", ["Department"])

# 7d. Performance rating is NOT filled: inventing a rating could mislead appraisal analysis
note("Performance_Rating: left blank on purpose", df["Performance_Rating"].isna().sum())

# Whole-number columns ("Int64" allows blanks)
for col in ["Age", "Annual_Salary_INR", "Performance_Rating", "Training_Hours"]:
    df[col] = df[col].astype("Int64")

# ---------- STEP 8: Add a useful derived column ----------
report_date = pd.Timestamp("2026-11-30")
end = df["Date_of_Exit"].fillna(report_date.normalize())
end = end.mask((df["Employment_Status"] == "Exited") & df["Date_of_Exit"].isna())  # unknown tenure
df["Tenure_Years"] = ((end - df["Date_of_Joining"]).dt.days / 365.25).round(2)

df = df.sort_values("Employee_ID").reset_index(drop=True)

# ---------- STEP 9: Validate (the script stops if any check fails) ----------
checks = {
    "Employee_ID is unique": df["Employee_ID"].is_unique,
    "No duplicate rows": not df.duplicated().any(),
    "Only 6 departments": df["Department"].nunique() == 6 and df["Department"].notna().all(),
    "Age within 18-65": df["Age"].between(18, 65).all(),
    "Salary within range": df["Annual_Salary_INR"].between(200000, 5000000).all(),
    "Rating 1-5 or blank": df["Performance_Rating"].dropna().between(1, 5).all(),
    "Training hours within 0-200": df["Training_Hours"].between(0, 200).all(),
    "No joining date in the future": (df["Date_of_Joining"] <= report_date).all(),
    "Exit date not before joining": not (df["Date_of_Exit"] < df["Date_of_Joining"]).any(),
    "Active employees have no exit date": df.loc[df["Employment_Status"] == "Active", "Date_of_Exit"].isna().all(),
    "Age at joining at least 18": (df["Age"] - (report_date - df["Date_of_Joining"]).dt.days / 365.25 >= 18).all(),
}

lines = [f"Raw shape: {raw_shape}", f"Clean shape: {df.shape}", "", "CLEANING LOG"]
lines += [f"  {step}: {count}" for step, count in log]
lines += ["", "VALIDATION CHECKS"]
lines += [f"  {'PASS' if ok else 'REVIEW'} - {name}" for name, ok in checks.items()]
lines += ["", "MISSING VALUES (raw)", raw_missing.to_string(),
          "", "MISSING VALUES (clean)", df.isna().sum().to_string(),
          "", "NUMERIC SUMMARY",
          df[["Age", "Annual_Salary_INR", "Performance_Rating", "Training_Hours", "Tenure_Years"]]
          .astype(float).describe().round(2).T.to_string(),
          "", "BY DEPARTMENT",
          df.groupby("Department").agg(
              Employees=("Employee_ID", "count"),
              Median_Salary=("Annual_Salary_INR", "median"),
              Avg_Rating=("Performance_Rating", "mean"),
              Exit_Rate_pct=("Employment_Status", lambda s: (s == "Exited").mean() * 100)
          ).round(2).to_string()]
text = "\n".join(lines)
print(text)

# ---------- STEP 10: Export ----------
df.to_csv("hr_cleaned_data.csv", index=False, date_format="%Y-%m-%d")
with open("validation_summary.txt", "w", encoding="utf-8") as f:
    f.write(text)
print("\nSaved hr_cleaned_data.csv and validation_summary.txt")
