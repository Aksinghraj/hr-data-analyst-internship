"""
Week 2: Statistical analysis and trend identification
Input : hr_cleaned_data.csv (from Week 1; the data is simulated)
Output: hr_analysis_results.xlsx and chart PNG files
Run   : python 3_analysis.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("hr_cleaned_data.csv")
df["Exited"] = (df["Employment_Status"] == "Exited").astype(int)

# Values filled in during Week 1 are hidden here, so statistics use observed data only
obs = df.copy()
for col in ["Age", "Annual_Salary_INR", "Training_Hours"]:
    obs.loc[obs[f"{col}_Imputed_Flag"], col] = np.nan

NUM = ["Age", "Annual_Salary_INR", "Performance_Rating", "Training_Hours", "Tenure_Years"]
LEVELS = ["Junior", "Mid", "Senior"]

# ---------- 1. Descriptive statistics ----------
rows = []
for col in NUM:
    x = obs[col].dropna()
    q1, q3 = x.quantile([.25, .75])
    rows.append({"Variable": col, "Count": len(x), "Mean": x.mean(), "Median": x.median(),
                 "Mode": x.mode().iloc[0], "Std_Dev": x.std(), "Variance": x.var(),
                 "Min": x.min(), "Q1": q1, "Q3": q3, "Max": x.max(), "IQR": q3 - q1,
                 "CV_pct": x.std() / x.mean() * 100, "Skewness": x.skew(),
                 "Excess_Kurtosis": x.kurt(), "Shapiro_p": stats.shapiro(x).pvalue})
descriptive = pd.DataFrame(rows)

def summary(group):
    return obs.groupby(group).agg(
        Employees=("Employee_ID", "count"), Mean_Age=("Age", "mean"),
        Median_Salary=("Annual_Salary_INR", "median"),
        Mean_Rating=("Performance_Rating", "mean"),
        Mean_Training=("Training_Hours", "mean"),
        Exit_Rate_pct=("Exited", lambda s: s.mean() * 100))
by_dept = summary("Department")
by_level = summary("Job_Level").reindex(LEVELS)
rating_counts = df["Performance_Rating"].value_counts().sort_index().rename("Employees")

# Trend: employees grouped by the year they joined
df["Joining_Year"] = pd.to_datetime(df["Date_of_Joining"]).dt.year
by_year = df.groupby("Joining_Year").agg(
    Joined=("Employee_ID", "count"), Have_Since_Exited=("Exited", "sum"))
by_year["Exited_pct"] = by_year["Have_Since_Exited"] / by_year["Joined"] * 100

# ---------- 2. Anomalies (1.5 x IQR rule) ----------
def outliers(x):
    q1, q3 = x.quantile([.25, .75])
    return (x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))
overall = outliers(obs["Annual_Salary_INR"])
within = obs.groupby("Job_Level")["Annual_Salary_INR"].transform(outliers).astype(bool)
anomalies = obs.loc[overall | within, ["Employee_ID", "Department", "Job_Level", "Annual_Salary_INR"]].copy()
anomalies["Outlier_Overall"] = overall[anomalies.index]
anomalies["Outlier_Within_Level"] = within[anomalies.index]

# ---------- 3. Correlations ----------
pearson = obs[NUM].corr(method="pearson")
spearman = obs[NUM].corr(method="spearman")
age_salary = [{"Group": "All employees",
               "Spearman_rho": spearman.loc["Age", "Annual_Salary_INR"]}]
for lvl in LEVELS:
    g = obs[obs["Job_Level"] == lvl][["Age", "Annual_Salary_INR"]].dropna()
    r = stats.spearmanr(g["Age"], g["Annual_Salary_INR"])
    age_salary.append({"Group": lvl, "Spearman_rho": r.statistic, "p_value": r.pvalue, "n": len(g)})
age_salary = pd.DataFrame(age_salary)

# ---------- 4. Hypothesis tests (significance level 0.05) ----------
tests = []
def add(question, method, n, statistic, p, effect_name, effect):
    tests.append({"Question": question, "Method": method, "n": n, "Statistic": statistic,
                  "p_value": p, "Effect_Measure": effect_name, "Effect_Size": effect})

# Spearman: rating is ordinal (1-5)
for col, label in [("Training_Hours", "training hours"), ("Annual_Salary_INR", "salary"),
                   ("Tenure_Years", "tenure"), ("Age", "age")]:
    g = obs[["Performance_Rating", col]].dropna()
    r = stats.spearmanr(g["Performance_Rating"], g[col])
    add(f"Is rating related to {label}?", "Spearman correlation", len(g),
        r.statistic, r.pvalue, "rho", r.statistic)

def kruskal(value, group, question):
    g = obs[[value, group]].dropna()
    samples = [s[value].values for _, s in g.groupby(group)]
    h, p = stats.kruskal(*samples)
    eps = max(0, (h - len(samples) + 1) / (len(g) - len(samples)))
    add(question, "Kruskal-Wallis", len(g), h, p, "epsilon squared", eps)

def mannwhitney(value, group, a, b, question):
    x = obs.loc[obs[group] == a, value].dropna()
    y = obs.loc[obs[group] == b, value].dropna()
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    add(question, "Mann-Whitney U", len(x) + len(y), u, p,
        "rank-biserial r", 2 * u / (len(x) * len(y)) - 1)

def chisquare(group, question):
    table = pd.crosstab(obs[group], obs["Exited"])
    chi, p, dof, expected = stats.chi2_contingency(table)
    assert expected.min() >= 5, "Chi-square assumption not met"
    v = np.sqrt(chi / (table.values.sum() * (min(table.shape) - 1)))
    add(question, "Chi-square", int(table.values.sum()), chi, p, "Cramer's V", v)

kruskal("Performance_Rating", "Department", "Does rating differ between departments?")
kruskal("Annual_Salary_INR", "Job_Level", "Does salary differ between job levels?")
mannwhitney("Annual_Salary_INR", "Gender", "Male", "Female", "Does salary differ by gender?")
mannwhitney("Performance_Rating", "Employment_Status", "Exited", "Active",
            "Do exited and active employees differ in rating?")
chisquare("Department", "Is attrition related to department?")
chisquare("Job_Level", "Is attrition related to job level?")
tests = pd.DataFrame(tests)

# Holm correction: guards against false positives when many tests are run
order = tests["p_value"].sort_values().index
m, running = len(tests), 0
for rank, i in enumerate(order):
    running = max(running, min(1, (m - rank) * tests.at[i, "p_value"]))
    tests.at[i, "p_Holm"] = running
tests["Significant_after_Holm"] = np.where(tests["p_Holm"] < 0.05, "Yes", "No")

# ---------- 5. Charts ----------
BLUE, INK, GRID = "#2a78d6", "#333333", "#e5e5e5"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "axes.edgecolor": "#999999", "text.color": INK})
def save(fig, name):
    fig.tight_layout()
    fig.savefig(name, dpi=180)
    plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(8, 5.6))
for ax, col, title in zip(axes.flat,
        ["Age", "Annual_Salary_INR", "Training_Hours", "Tenure_Years"],
        ["Age (years)", "Annual salary (INR lakh)", "Training hours", "Tenure (years)"]):
    x = obs[col].dropna() / (100000 if col == "Annual_Salary_INR" else 1)
    ax.hist(x, bins=np.linspace(-0.5, 80.5, 10) if col == "Training_Hours" else 18, color=BLUE, edgecolor="white")
    ax.axvline(x.median(), color=INK, linestyle="--", linewidth=1)
    ax.set_title(title); ax.set_ylabel("Employees"); ax.grid(axis="y", color=GRID)
save(fig, "chart1_distributions.png")

fig, ax = plt.subplots(figsize=(7, 3.4))
ax.bar(rating_counts.index.astype(int), rating_counts.values, color=BLUE, width=.65)
for k, v in rating_counts.items():
    ax.text(k, v + 2, str(v), ha="center")
ax.set(title="Performance rating distribution", xlabel="Rating", ylabel="Employees")
ax.grid(axis="y", color=GRID)
save(fig, "chart2_ratings.png")

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.boxplot([obs.loc[obs["Job_Level"] == l, "Annual_Salary_INR"].dropna() / 100000 for l in LEVELS],
           tick_labels=LEVELS, medianprops={"color": BLUE, "linewidth": 2})
ax.set(title="Salary by job level", ylabel="Annual salary (INR lakh)"); ax.grid(axis="y", color=GRID)
save(fig, "chart3_salary_box.png")

fig, ax = plt.subplots(figsize=(7, 3.8))
g = obs[["Training_Hours", "Performance_Rating"]].dropna()
jitter = np.random.default_rng(1).uniform(-.15, .15, len(g))   # only spreads dots visually
ax.scatter(g["Training_Hours"], g["Performance_Rating"] + jitter, s=18, color=BLUE, alpha=.5)
ax.set(title="Training hours and performance rating", xlabel="Training hours", ylabel="Rating")
ax.grid(color=GRID)
save(fig, "chart4_training_scatter.png")

fig, ax = plt.subplots(figsize=(6.4, 4.8))
names = ["Age", "Salary", "Rating", "Training", "Tenure"]
im = ax.imshow(spearman, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
    "d", ["#e34948", "#f0efec", "#2a78d6"]), vmin=-1, vmax=1)
ax.set_xticks(range(5), names); ax.set_yticks(range(5), names)
for i in range(5):
    for j in range(5):
        v = spearman.iloc[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if abs(v) > .6 else INK)
fig.colorbar(im, ax=ax, label="Spearman rho")
ax.set_title("Correlation matrix")
save(fig, "chart5_correlation.png")

fig, ax = plt.subplots(figsize=(7, 3.6))
e = by_dept["Exit_Rate_pct"].sort_values()
ax.barh(e.index, e.values, color=BLUE, height=.65)
for i, v in enumerate(e.values):
    ax.text(v - .3, i, f"{v:.1f}%", va="center", ha="right", color="white")
ax.axvline(df["Exited"].mean() * 100, color=INK, linestyle="--", linewidth=1, ymax=.97)
ax.set(title="Exit rate by department (dashed line: company average)", xlabel="Exited (%)")
ax.set_xlim(0, e.max() * 1.15)
save(fig, "chart6_exit_rate.png")

# ---------- 6. Export ----------
with pd.ExcelWriter("hr_analysis_results.xlsx", engine="openpyxl") as xl:
    descriptive.round(4).to_excel(xl, sheet_name="Descriptive", index=False)
    by_dept.round(2).to_excel(xl, sheet_name="By_Department")
    by_level.round(2).to_excel(xl, sheet_name="By_Job_Level")
    rating_counts.to_excel(xl, sheet_name="Rating_Counts")
    by_year.round(2).to_excel(xl, sheet_name="Joining_Year_Trend")
    pearson.round(4).to_excel(xl, sheet_name="Pearson")
    spearman.round(4).to_excel(xl, sheet_name="Spearman")
    age_salary.round(4).to_excel(xl, sheet_name="Age_Salary_by_Level", index=False)
    tests.to_excel(xl, sheet_name="Hypothesis_Tests", index=False)
    anomalies.to_excel(xl, sheet_name="Salary_Outliers", index=False)
    for ws in xl.book.worksheets:
        ws.freeze_panes = "B2"
        for column in ws.columns:
            width = max(len(str(c.value if c.value is not None else "")) for c in column)
            ws.column_dimensions[column[0].column_letter].width = min(width + 2, 52)

pd.set_option("display.width", 250)
for name, table in [("DESCRIPTIVE", descriptive.set_index("Variable").T), ("DEPARTMENT", by_dept),
                    ("LEVEL", by_level), ("RATINGS", rating_counts), ("YEAR", by_year),
                    ("SPEARMAN", spearman), ("PEARSON", pearson), ("AGE-SALARY", age_salary),
                    ("TESTS", tests)]:
    print(f"\n== {name} ==\n{table.round(4).to_string()}")
print("\nOverall exit rate %:", round(df["Exited"].mean() * 100, 2), "| exited:", df["Exited"].sum())
print("Salary outliers overall:", overall.sum(), "| within level:", within.sum())
print(anomalies.groupby(["Job_Level", "Outlier_Overall", "Outlier_Within_Level"]).size())
