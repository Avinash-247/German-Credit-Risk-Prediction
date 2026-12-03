# German Credit Risk Prediction

**Project 1 | 2023**
**Tech Stack:** Python, SQL (SQLite), Pandas, NumPy, Scikit-Learn, Matplotlib

---

## About the Project

I built a machine learning model to check whether a person will repay a loan or not. Banks lose money when they give loans to people who cannot pay them back, so the goal of this project is to help a bank decide **who is a low-risk borrower (good) and who is a high-risk borrower (bad)** before giving the loan.

For this I used the German Credit dataset, which has details of 1,000 loan applicants such as age, job, housing, savings account, checking account, loan amount, loan duration and loan purpose.

I used two types of models:

1. **Logistic Regression**: a simple model that is good for yes/no (binary) predictions and is easy to explain.
2. **Random Forest**: a model that combines many decision trees. It handles complex patterns better and reduces overfitting.

After comparing both models, **Random Forest gave the better accuracy and more balanced results** (add your real numbers here: Accuracy = __%, Recall = __%, ROC-AUC = __).

I also checked the model for **fairness** by comparing its performance across gender and age groups, so that it does not treat one group unfairly.

---

## STAR Method Explanation

### S - Situation
Banks give loans to thousands of people, but some borrowers fail to repay. This causes financial loss. Checking every applicant by hand is slow and can be unfair or inconsistent. A bank needs a fast, data-based way to identify risky borrowers.

### T - Task
My task was to build a complete machine learning pipeline that predicts whether an applicant is **low risk or high risk**. This included cleaning the data, analysing it, creating useful features, training models, comparing them, and choosing the best one.

### A - Action
- **Cleaned the data:** removed duplicates and handled missing values in the savings and checking account columns (treated "missing" as its own category called *unknown*).
- **Used SQL:** loaded the data into a SQLite database and wrote queries to find the default rate by loan purpose and by checking account status.
- **Did EDA (Exploratory Data Analysis):** checked class balance, and how loan amount and duration relate to risk, using charts.
- **Feature engineering:** created new columns such as *monthly payment*, *log of credit amount* and *age group*.
- **Preprocessing:** scaled numeric columns with StandardScaler and converted text columns to numbers with OneHotEncoder, all inside a Scikit-Learn **Pipeline** to avoid data leakage.
- **Handled imbalance:** the "bad" class is the smaller one, so I used `class_weight="balanced"`.
- **Trained two models:** Logistic Regression and Random Forest.
- **Evaluated them** using accuracy, precision, recall, F1-score, ROC-AUC, 5-fold cross-validation and a confusion matrix.
- **Checked fairness:** compared accuracy and the high-risk flag rate across gender and age groups.

### R - Result
- Random Forest performed better than Logistic Regression, with higher accuracy and better balance between good and bad predictions (fill in: Accuracy __%, Recall __%, ROC-AUC __).
- The model identified the main factors that affect loan risk, such as checking account status, loan amount, duration and age.
- I learned how to build a full ML pipeline, choose the right metrics for imbalanced data, and think about fairness in financial AI.

---

## Project Structure

```
german_credit_risk/
│
├── data/
│   └── german_credit.csv        # Dataset
│
├── outputs/
│   ├── eda.png                  # EDA charts
│   ├── confusion_matrices.png   # Confusion matrix of both models
│   ├── feature_importance.png   # Top features from Random Forest
│   ├── model_comparison.csv     # Metrics of both models
│   └── fairness_check.csv       # Results by gender and age group
│
├── generate_data.py             # Creates sample dataset
├── credit_risk.py               # Main project code
├── requirements.txt             # Libraries needed
└── README.md                    # Project explanation (this file)
```

---

## Explanation of Each File

### `data/german_credit.csv`
The dataset. Each row is one loan applicant. Columns: Age, Sex, Job, Housing, Saving_accounts, Checking_account, Credit_amount, Duration, Purpose, and **Risk** (good / bad), which is the value we want to predict.

### `generate_data.py`
Creates a sample `german_credit.csv` with the same columns as the real German Credit dataset, so the project can run even without downloading anything. If you already have the real dataset, you can skip this file and save the real one in the `data` folder.

### `credit_risk.py`
The main file. It runs the whole pipeline step by step:

| Step | What it does |
|------|--------------|
| 1. Load | Reads the CSV file using Pandas |
| 2. SQL | Loads data into SQLite and runs queries for default rate by purpose and checking account |
| 3. Cleaning | Removes duplicates, fills missing values, creates the target column (1 = bad, 0 = good) |
| 4. EDA | Saves charts of class balance, credit amount and duration |
| 5. Feature engineering | Creates monthly payment, log amount and age group; splits data into 80% train and 20% test |
| 6. Models | Trains Logistic Regression and Random Forest inside a Pipeline |
| 7. Evaluation | Calculates accuracy, precision, recall, F1, ROC-AUC, cross-validation and confusion matrices |
| 8. Feature importance | Shows which features matter most in Random Forest |
| 9. Fairness check | Compares model results across gender and age groups |

### `requirements.txt`
List of Python libraries needed: pandas, numpy, scikit-learn, matplotlib.

### `outputs/` folder
Created automatically when the code runs:
- **eda.png:** shows the data patterns.
- **confusion_matrices.png:** shows how many good and bad applicants each model predicted correctly and wrongly.
- **feature_importance.png:** shows the top 10 features that influence the risk prediction.
- **model_comparison.csv:** a table comparing both models on all metrics.
- **fairness_check.csv:** shows whether the model performs similarly for different genders and age groups.

---

## How to Run

```bash
# 1. Install libraries
pip install -r requirements.txt

# 2. (Optional) Create sample data. Skip if you have the real dataset.
python generate_data.py

# 3. Run the project
python credit_risk.py
```

All results will be printed in the terminal and saved in the `outputs/` folder.

---

## Evaluation Metrics Explained

- **Accuracy:** out of all predictions, how many were correct.
- **Precision:** out of the people the model called "high risk", how many really were high risk.
- **Recall:** out of all the truly high-risk people, how many the model caught. This is very important in banking, because missing a risky borrower costs money.
- **F1-score:** balance between precision and recall.
- **ROC-AUC:** how well the model separates good and bad borrowers overall.
- **Confusion Matrix:** a table of correct and wrong predictions for "good" vs "bad" cases.

---

## Why Random Forest Performed Better

Logistic Regression draws a straight-line boundary between good and bad borrowers. Random Forest builds many decision trees and combines their votes, so it can capture more complex patterns (for example, a high loan amount is only risky when combined with a long duration and a low savings balance). Combining many trees also reduces overfitting.

---

## Key Learnings

- How to clean and prepare financial data properly.
- How to use SQL together with Pandas for data analysis.
- Why a Pipeline prevents data leakage.
- Why accuracy alone is not enough for imbalanced data, and why recall and ROC-AUC matter.
- Why fairness checks are important when AI is used for lending decisions.

---

## Future Improvements

- Tune hyperparameters with GridSearchCV.
- Adjust the decision threshold to increase recall.
- Add SHAP to explain individual predictions.
- Build a Streamlit web app where a user enters applicant details and gets a risk prediction.

---

## Note

Sex and age are sensitive attributes. In a real bank system these should be carefully reviewed or removed, and the model should be regularly checked for bias.