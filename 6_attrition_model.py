"""
Week 4: predict whether an employee will leave within 12 months.
Input : hr_attrition_model_data.csv
Output: attrition_model.joblib, model_results.txt, test_predictions.csv, model_*.png
Run   : python 6_attrition_model.py
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
    train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
df = pd.read_csv("hr_attrition_model_data.csv")
target = "Left_Within_12_Months"
numeric = ["Tenure_Years", "Salary_Ratio", "Performance_Rating", "Training_Hours",
           "Job_Satisfaction", "Years_Since_Promotion", "Commute_km"]
categorical = ["Department", "Job_Level", "Overtime"]
X, y = df[numeric + categorical], df[target]            # Employee_ID is not a predictor

# 1. Split first, so the test set stays unseen until the final evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=.25, stratify=y, random_state=SEED)

# 2. Preprocessing sits inside the pipeline, so it learns from training folds only
prep = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), categorical)])

# 3. Models and the settings to try
candidates = {
    "Baseline": (DummyClassifier(strategy="prior"), {}),
    "Logistic Regression": (LogisticRegression(max_iter=2000),
        {"model__C": [.01, .1, 1, 10], "model__class_weight": [None, "balanced"]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
        {"model__max_depth": [3, 4, 5, 6], "model__min_samples_leaf": [10, 25, 50],
         "model__class_weight": [None, "balanced"]}),
    "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=SEED),
        {"model__max_depth": [4, 6, 10], "model__min_samples_leaf": [5, 15, 30],
         "model__class_weight": [None, "balanced"]}),
}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
fitted, rows = {}, []
for name, (model, grid) in candidates.items():
    search = GridSearchCV(Pipeline([("prep", prep), ("model", model)]), grid,
                          cv=cv, scoring="roc_auc")
    search.fit(X_train, y_train)
    fitted[name] = search
    rows.append({"Model": name, "CV_AUC": search.best_score_,
                 "CV_AUC_std": search.cv_results_["std_test_score"][search.best_index_],
                 "Best_Settings": str(search.best_params_)})
comparison = pd.DataFrame(rows)

# 4. Choose the model by cross-validation (never by test results)
best_name = comparison.loc[comparison["CV_AUC"].idxmax(), "Model"]
best = fitted[best_name].best_estimator_

# 5. Choose the decision threshold from out-of-fold training predictions (best F1)
oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
thresholds = np.round(np.arange(.10, .61, .01), 2)
threshold = float(thresholds[np.argmax([f1_score(y_train, oof >= t) for t in thresholds])])

def metrics(prob, t):
    pred = (prob >= t).astype(int)
    return {"Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred),
            "ROC_AUC": roc_auc_score(y_test, prob),
            "PR_AUC": average_precision_score(y_test, prob),
            "Brier": brier_score_loss(y_test, prob)}

# 6. Final evaluation on the test set
probs = {n: s.predict_proba(X_test)[:, 1] for n, s in fitted.items()}
test_table = pd.DataFrame({n: metrics(p, .5) for n, p in probs.items()}).T
prob = probs[best_name]
thr_table = pd.DataFrame({"threshold 0.50": metrics(prob, .5),
                          f"threshold {threshold:.2f}": metrics(prob, threshold)}).T
pred = (prob >= threshold).astype(int)
matrix = confusion_matrix(y_test, pred)

boot_rng = np.random.default_rng(SEED)           # uncertainty of the test AUC
boot = []
for _ in range(2000):
    i = boot_rng.integers(0, len(y_test), len(y_test))
    boot.append(roc_auc_score(y_test.iloc[i], prob[i]))
ci = np.percentile(boot, [2.5, 97.5])

importance = permutation_importance(best, X_test, y_test, scoring="roc_auc",
                                    n_repeats=30, random_state=SEED)
importance = pd.Series(importance.importances_mean, index=X.columns).sort_values()

# Risk bands: do higher scores really mean more leavers?
bands = pd.qcut(prob, 5, labels=["Lowest", "Low", "Middle", "High", "Highest"])
band_table = pd.DataFrame({"band": bands, "left": y_test.values}).groupby(
    "band", observed=True)["left"].agg(["count", "sum", "mean"])

# ---------- Charts ----------
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#777777"
styles = {"Baseline": (GREY, ":"), "Logistic Regression": (BLUE, "-"),
          "Decision Tree": (ORANGE, "--"), "Random Forest": (GREEN, "-.")}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.tight_layout(); fig.savefig(name, dpi=180); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 4.6))
for n, p in probs.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    ax.plot(fpr, tpr, color=styles[n][0], linestyle=styles[n][1], linewidth=2,
            label=f"{n} (AUC {roc_auc_score(y_test, p):.3f})")
ax.set(title="ROC curves (test set)", xlabel="False positive rate", ylabel="True positive rate (recall)")
ax.legend(loc="lower right"); save(fig, "model_roc_curves.png")

fig, ax = plt.subplots(figsize=(6.4, 4.4))
for n, p in probs.items():
    if n == "Baseline": continue
    pr, rc, _ = precision_recall_curve(y_test, p)
    ax.plot(rc, pr, color=styles[n][0], linestyle=styles[n][1], linewidth=2, label=n)
ax.axhline(y_test.mean(), color=GREY, linestyle=":", label="No skill")
ax.set(title="Precision-recall curves (test set)", xlabel="Recall", ylabel="Precision")
ax.legend(); save(fig, "model_precision_recall.png")

fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(matrix, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=16,
                color="white" if matrix[i, j] > matrix.max() / 2 else "black")
ax.set_xticks([0, 1], ["Stay", "Leave"]); ax.set_yticks([0, 1], ["Stayed", "Left"])
ax.set(title=f"Confusion matrix (threshold {threshold:.2f})", xlabel="Predicted", ylabel="Actual")
save(fig, "model_confusion_matrix.png")

fig, ax = plt.subplots(figsize=(6.8, 4))
ax.barh([c.replace("_", " ") for c in importance.index], importance.values, color=BLUE)
ax.axvline(0, color=GREY, linewidth=1)
ax.set(title=f"Feature importance: {best_name}", xlabel="Drop in test ROC AUC when shuffled")
save(fig, "model_feature_importance.png")

fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.bar(band_table.index.astype(str), band_table["mean"] * 100, color=BLUE)
for k, v in enumerate(band_table["mean"] * 100):
    ax.text(k, v + .8, f"{v:.0f}%", ha="center")
ax.set(title="Actual leavers in each predicted risk group (test set)",
       xlabel="Predicted risk (five equal groups)", ylabel="Left within 12 months (%)")
save(fig, "model_risk_groups.png")

# ---------- Save model and results ----------
joblib.dump({"model": best, "threshold": threshold, "features": list(X.columns)},
            "attrition_model.joblib")
pd.DataFrame({"Employee_ID": df.loc[X_test.index, "Employee_ID"], "Actual": y_test,
              "Probability": prob.round(4), "Predicted": pred}).to_csv("test_predictions.csv", index=False)

pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 120)
out = [f"Rows: {len(df)}  Train: {len(X_train)}  Test: {len(X_test)}",
       f"Attrition rate all/train/test: {y.mean():.4f} / {y_train.mean():.4f} / {y_test.mean():.4f}",
       f"Missing values:\n{X.isna().sum()[lambda s: s > 0].to_string()}",
       "\nCROSS-VALIDATION\n" + comparison.round(4).to_string(index=False),
       f"\nSelected model: {best_name}   Threshold: {threshold:.2f}",
       "\nTEST RESULTS (threshold 0.50)\n" + test_table.round(3).to_string(),
       "\nSELECTED MODEL BY THRESHOLD\n" + thr_table.round(3).to_string(),
       f"\nConfusion matrix [[TN FP][FN TP]]: {matrix.tolist()}",
       f"Test ROC AUC 95% interval: {ci[0]:.3f} to {ci[1]:.3f}",
       "\nPERMUTATION IMPORTANCE\n" + importance[::-1].round(4).to_string(),
       "\nRISK GROUPS\n" + band_table.round(3).to_string()]
if best_name == "Logistic Regression":
    names = best.named_steps["prep"].get_feature_names_out()
    coef = pd.Series(best.named_steps["model"].coef_[0], index=names).sort_values()
    out.append("\nCOEFFICIENTS (numeric features are per 1 standard deviation)\n" + coef.round(3).to_string())
text = "\n".join(out)
print(text)
with open("model_results.txt", "w") as f:
    f.write(text)
