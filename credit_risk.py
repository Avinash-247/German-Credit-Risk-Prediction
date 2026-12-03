"""
German Credit Risk Prediction
Stack: Python, SQL (SQLite), Pandas, NumPy, Scikit-Learn
Pipeline: load -> SQL queries -> clean -> EDA -> feature engineering -> train -> evaluate -> fairness check
"""
import sqlite3
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
                             classification_report)

RANDOM_STATE = 42

# ---------------------------------------------------------------- 1. LOAD
df = pd.read_csv("data/german_credit.csv")
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
print("Shape:", df.shape)

# ---------------------------------------------------------------- 2. SQL
# Load into an in-memory SQLite DB and query it like a bank analyst would.
conn = sqlite3.connect(":memory:")
df.to_sql("applicants", conn, index=False)

q_purpose = """
SELECT Purpose,
       COUNT(*)                                            AS applicants,
       ROUND(AVG(Credit_amount), 0)                        AS avg_amount,
       ROUND(100.0 * SUM(Risk = 'bad') / COUNT(*), 1)      AS bad_rate_pct
FROM applicants
GROUP BY Purpose
ORDER BY bad_rate_pct DESC;
"""
q_checking = """
SELECT COALESCE(Checking_account, 'no info') AS checking_account,
       COUNT(*) AS applicants,
       ROUND(100.0 * SUM(Risk = 'bad') / COUNT(*), 1) AS bad_rate_pct
FROM applicants
GROUP BY 1
ORDER BY bad_rate_pct DESC;
"""
print("\n[SQL] Default rate by loan purpose\n", pd.read_sql(q_purpose, conn))
print("\n[SQL] Default rate by checking account status\n", pd.read_sql(q_checking, conn))
conn.close()

# ---------------------------------------------------------------- 3. CLEANING
print("\nMissing values:\n", df.isna().sum()[df.isna().sum() > 0])
df = df.drop_duplicates()
for col in ["Saving_accounts", "Checking_account"]:
    df[col] = df[col].fillna("unknown")          # missing = its own category (informative)

df["Target"] = (df["Risk"] == "bad").astype(int)  # 1 = high risk, 0 = low risk

# ---------------------------------------------------------------- 4. EDA
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
df["Risk"].value_counts().plot.bar(ax=ax[0], color=["#2a9d8f", "#e76f51"], title="Class balance")
df.boxplot(column="Credit_amount", by="Risk", ax=ax[1]); ax[1].set_title("Credit amount by risk")
df.boxplot(column="Duration", by="Risk", ax=ax[2]);      ax[2].set_title("Duration by risk")
plt.suptitle(""); plt.tight_layout(); plt.savefig("outputs/eda.png", dpi=120); plt.close()

# ---------------------------------------------------------------- 5. FEATURE ENGINEERING
df["Monthly_payment"] = df["Credit_amount"] / df["Duration"]
df["Log_amount"] = np.log1p(df["Credit_amount"])
df["Age_group"] = pd.cut(df["Age"], [0, 25, 35, 50, 120], labels=["<25", "25-35", "35-50", "50+"])

num_cols = ["Age", "Credit_amount", "Duration", "Monthly_payment", "Log_amount", "Job"]
cat_cols = ["Sex", "Housing", "Saving_accounts", "Checking_account", "Purpose"]
X, y = df[num_cols + cat_cols], df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

# ---------------------------------------------------------------- 6. MODELS
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5,
                                            class_weight="balanced", random_state=RANDOM_STATE),
}
pipes, rows = {}, []
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for i, (name, clf) in enumerate(models.items()):
    pipe = Pipeline([("prep", pre), ("model", clf)]).fit(X_train, y_train)
    pipes[name] = pipe
    pred, proba = pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1]
    cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc").mean()
    rows.append({"Model": name,
                 "Accuracy": accuracy_score(y_test, pred),
                 "Precision": precision_score(y_test, pred),
                 "Recall": recall_score(y_test, pred),
                 "F1": f1_score(y_test, pred),
                 "ROC-AUC": roc_auc_score(y_test, proba),
                 "CV ROC-AUC": cv})
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=["good", "bad"]).plot(ax=ax[i], colorbar=False)
    ax[i].set_title(name)
    print(f"\n=== {name} ===\n", classification_report(y_test, pred, target_names=["good (low risk)", "bad (high risk)"]))
plt.tight_layout(); plt.savefig("outputs/confusion_matrices.png", dpi=120); plt.close()

results = pd.DataFrame(rows).set_index("Model").round(3)
print("\nMODEL COMPARISON\n", results)
results.to_csv("outputs/model_comparison.csv")

# ---------------------------------------------------------------- 7. FEATURE IMPORTANCE
rf = pipes["Random Forest"]
names = rf["prep"].get_feature_names_out()
imp = pd.Series(rf["model"].feature_importances_, index=names).sort_values().tail(10)
imp.plot.barh(figsize=(7, 4), title="Top 10 features (Random Forest)")
plt.tight_layout(); plt.savefig("outputs/feature_importance.png", dpi=120); plt.close()

# ---------------------------------------------------------------- 8. FAIRNESS CHECK
best = results["ROC-AUC"].idxmax()
test = X_test.copy()
test["y"], test["pred"] = y_test, pipes[best].predict(X_test)
test["Age_group"] = pd.cut(test["Age"], [0, 25, 35, 50, 120], labels=["<25", "25-35", "35-50", "50+"])
fair = pd.concat({
    "by_sex": test.groupby("Sex").apply(lambda g: pd.Series({
        "n": len(g), "accuracy": accuracy_score(g.y, g.pred), "flagged_high_risk": g.pred.mean()})),
    "by_age": test.groupby("Age_group", observed=True).apply(lambda g: pd.Series({
        "n": len(g), "accuracy": accuracy_score(g.y, g.pred), "flagged_high_risk": g.pred.mean()})),
}).round(3)
print(f"\nFAIRNESS CHECK ({best})\n", fair)
fair.to_csv("outputs/fairness_check.csv")
print(f"\nBest model by ROC-AUC: {best}")
