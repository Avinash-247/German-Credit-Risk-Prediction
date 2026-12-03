"""
Creates data/german_credit.csv with the same columns as the UCI German Credit dataset.
If you have the real dataset (UCI or Kaggle), save it as data/german_credit.csv with a
'Risk' column ('good'/'bad') and skip this script. This synthetic version lets the
project run end-to-end offline.
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
n = 1000

df = pd.DataFrame({
    "Age": rng.integers(19, 75, n),
    "Sex": rng.choice(["male", "female"], n, p=[0.69, 0.31]),
    "Job": rng.choice([0, 1, 2, 3], n, p=[0.02, 0.20, 0.63, 0.15]),
    "Housing": rng.choice(["own", "rent", "free"], n, p=[0.71, 0.18, 0.11]),
    "Saving_accounts": rng.choice(["little", "moderate", "quite rich", "rich", None], n, p=[0.55, 0.10, 0.06, 0.05, 0.24]),
    "Checking_account": rng.choice(["little", "moderate", "rich", None], n, p=[0.27, 0.27, 0.06, 0.40]),
    "Credit_amount": np.round(rng.lognormal(7.8, 0.75, n)).astype(int),
    "Duration": rng.choice([6, 12, 18, 24, 30, 36, 48, 60], n, p=[.08, .30, .15, .22, .06, .09, .08, .02]),
    "Purpose": rng.choice(["car", "radio/TV", "furniture/equipment", "business", "education", "repairs", "vacation/others"],
                          n, p=[.34, .28, .18, .10, .06, .02, .02]),
})

# risk score -> probability of "bad" (rule-based so models can learn real signal)
score = (
    -1.0
    + 0.00045 * df["Credit_amount"]
    + 0.05 * df["Duration"]
    - 0.015 * (df["Age"] - 35).clip(upper=30)
    + 0.6 * (df["Checking_account"] == "little")
    - 0.5 * (df["Checking_account"] == "rich")
    + 0.4 * (df["Saving_accounts"] == "little")
    - 0.6 * (df["Saving_accounts"].isin(["quite rich", "rich"]))
    + 0.3 * (df["Housing"] == "rent")
    + rng.normal(0, 0.35, n)
)
p_bad = 1 / (1 + np.exp(-(score - 3.0)))
df["Risk"] = np.where(rng.random(n) < p_bad, "bad", "good")

df.to_csv("data/german_credit.csv", index=False)
print(df.shape, df["Risk"].value_counts(normalize=True).round(2).to_dict())
