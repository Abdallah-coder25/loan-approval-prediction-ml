# 0) Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1) Importing the data in the Notebook Environment
test = pd.read_csv("../Data/test.csv")
train = pd.read_csv("../Data/train.csv")
df = pd.concat([test,train] , ignore_index=True)
print(df.shape)

# 2) Inspect data
df.info()
print(df.isnull().sum())
print(df.describe())
print("Credit_History:", df["Credit_History"].unique())
print("Loan_Amount_Term:", df["Loan_Amount_Term"].unique())
print(df.select_dtypes(include=["object", "string"]).nunique())
print(df["Property_Area"].value_counts())
print(df["Dependents"].value_counts())

# 3) Keep raw copy and fix Dependents
df_raw = df.copy()
df["Dependents"] = df["Dependents"].replace("3+", "3")

# 4) Outlier analysis (1.5 * IQR rule)
def iqr_report(data, col):
    s = data[col].dropna()
    q1, q2, q3 = s.quantile([0.25, 0.50, 0.75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = s[(s < lower) | (s > upper)]
    print(f"\n{col}: Q1={q1:.2f}, Q2={q2:.2f}, Q3={q3:.2f}, "
          f"IQR={iqr:.2f}, lower={lower:.2f}, upper={upper:.2f}, "
          f"outliers={len(outliers)}")
    return {"Q1": q1, "Q2": q2, "Q3": q3, "IQR": iqr,
            "lower": lower, "upper": upper, "outliers": outliers}

iqr_results = {}
for col in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]:
    iqr_results[col] = iqr_report(df, col)

# 5) Numeric plots
removeNA_df = df.dropna()   # for plotting only
def plot_num(col):
    values = df[col].dropna()
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(values, kde=True, ax=ax[0])
    ax[0].set_title(f"Distribution: {col}")
    sns.boxplot(x=values, ax=ax[1])
    ax[1].set_title(f"Boxplot: {col}")
    plt.tight_layout()
    plt.show()

for col in ["LoanAmount", "ApplicantIncome", "CoapplicantIncome", "Loan_Amount_Term"]:
    plot_num(col)

# 6) Categorical plots
df["Loan_Amount_Term"].value_counts().sort_index().plot(kind="bar", figsize=(8, 4))
plt.title("Loan Amount Term")
plt.tight_layout()
plt.show()

cats = ["Gender", "Married", "Dependents", "Education",
        "Self_Employed", "Credit_History", "Property_Area", "Loan_Status"]
fig, axes = plt.subplots(4, 2, figsize=(12, 16))
for col, ax in zip(cats, axes.flat):
    df[col].value_counts(dropna=False).plot(kind="bar", ax=ax, title=col)
    ax.set_ylabel("Count")
plt.tight_layout()
plt.show()

def cross(col):
    t = pd.crosstab(df[col], df["Loan_Status"])
    print(t)
    t.plot(kind="bar", stacked=True, figsize=(7, 4))
    plt.title(f"{col} vs Loan_Status")
    plt.tight_layout()
    plt.show()

for col in ["Gender", "Married", "Dependents", "Education",
            "Self_Employed", "Credit_History", "Property_Area"]:
    cross(col)

# 7) Scatter plots
for col in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]:
    plt.scatter(df[col], df["Loan_Status"].map({"N": 0, "Y": 1}), alpha=0.5)
    plt.xlabel(col)
    plt.ylabel("Loan_Status (N=0, Y=1)")
    plt.tight_layout()
    plt.show()

# 7) Boxplots by target
for col in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]:
    sns.boxplot(data=df, x="Loan_Status", y=col)
    plt.title(f"{col} by Loan_Status")
    plt.tight_layout()
    plt.show()

print(df.groupby("Loan_Status")[["ApplicantIncome", "CoapplicantIncome",
                                 "LoanAmount", "Loan_Amount_Term"]].median())

# 8) Modeling — train on train.csv, evaluate on test.csv
X_train = train.drop(columns=["Loan_ID", "Loan_Status"]).copy()
y_train = train["Loan_Status"].copy()
X_test = test.drop(columns=["Loan_ID", "Loan_Status"]).copy()
y_test = test["Loan_Status"].copy()

for frame in [X_train, X_test]:
    frame["Dependents"] = frame["Dependents"].replace("3+", "3")
for frame in [X_train, X_test]:
    frame["Credit_History"] = frame["Credit_History"].astype("object")

numeric_features = X_train.select_dtypes(include=np.number).columns.tolist()
categorical_features = X_train.select_dtypes(exclude=np.number).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000, class_weight=None))
])
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred, labels=["N", "Y"]))
print("Classification Report:\n",
      classification_report(y_test, pred, labels=["N", "Y"], zero_division=0))

