"""
Task 1: Data Cleaning & Preprocessing - Titanic Dataset
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# STEP 1: Import the dataset and explore basic info
df = pd.read_csv("Titanic-Dataset.csv")
print("Shape (rows, columns):", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nData types / non-null counts:")
df.info()
print("\nMissing values per column:\n", df.isnull().sum())
print("\nSummary statistics:\n", df.describe())

# STEP 2: Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].median())            # numeric -> median
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])  # category -> mode
df = df.drop(columns=["Cabin"])                             # ~77% missing -> drop
df = df.drop(columns=["PassengerId", "Name", "Ticket"])     # not useful for a model
print("\nMissing values after cleaning:\n", df.isnull().sum())

# STEP 3: Encode categorical features
df["Sex"] = df["Sex"].map({"male": 1, "female": 0})                  # label encoding
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True, dtype=int)  # one-hot
print("\nColumns after encoding:", list(df.columns))

# STEP 4: Boxplots BEFORE removing outliers
num_cols = ["Age", "Fare", "SibSp", "Parch"]
plt.figure(figsize=(14, 4))
for i, col in enumerate(num_cols, 1):
    plt.subplot(1, 4, i)
    sns.boxplot(y=df[col])
    plt.title(col)
plt.suptitle("Boxplots BEFORE removing outliers")
plt.tight_layout()
plt.savefig("boxplots_before.png", dpi=120)
plt.show()          # shows the plot (close the window to continue)

# STEP 5: Remove outliers using the IQR rule
def remove_outliers_iqr(data, column):
    q1 = data[column].quantile(0.25)
    q3 = data[column].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return data[(data[column] >= lower) & (data[column] <= upper)]
rows_before = len(df)
for col in ["Age", "Fare"]:
    df = remove_outliers_iqr(df, col)
print(f"\nRows before outlier removal: {rows_before}, after: {len(df)}")

# Boxplots AFTER removing outliers
plt.figure(figsize=(14, 4))
for i, col in enumerate(num_cols, 1):
    plt.subplot(1, 4, i)
    sns.boxplot(y=df[col])
    plt.title(col)
plt.suptitle("Boxplots AFTER removing outliers (Age, Fare)")
plt.tight_layout()
plt.savefig("boxplots_after.png", dpi=120)
plt.show()

# STEP 6: Standardize numerical features (mean=0, std=1)
scaler = StandardScaler()
df[["Age", "Fare"]] = scaler.fit_transform(df[["Age", "Fare"]])
print("\nAfter standardization:\n", df[["Age", "Fare"]].describe().loc[["mean", "std"]])

# Save the cleaned data
df.to_csv("titanic_cleaned.csv", index=False)
print("\nSaved titanic_cleaned.csv with shape", df.shape)
