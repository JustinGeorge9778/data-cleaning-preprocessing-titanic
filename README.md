# Task 1: Data Cleaning & Preprocessing (Titanic Dataset)

## Objective
Learn how to clean and prepare raw data for machine learning: handle missing values, encode categorical features, scale numeric features, and detect/remove outliers.

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## Project Structure
```
├── data_cleaning.py          # full cleaning script
├── Titanic-Dataset.csv       # raw dataset (891 rows, 12 columns)
├── titanic_cleaned.csv       # cleaned dataset (718 rows, 9 columns)
├── boxplots_before.png       # outliers before removal
├── boxplots_after.png        # outliers after removal
├── 1_explore_data.png
├── 2_missing_and_summary.png
├── 3_after_cleaning_encoding_outliers_scaling.png
├── 4_cleaned_data_preview.png
└── README.md
```

## Steps Performed
1. **Import & explore** the data with `shape`, `head()`, `info()`, `isnull().sum()` and `describe()`.
   Missing values found: Age (177), Cabin (687), Embarked (2).
2. **Handle missing values**
   - Age: filled with the **median**
   - Embarked: filled with the **mode**
   - Cabin: **dropped** (about 77% missing)
   - PassengerId, Name, Ticket: dropped (identifiers / free text)
3. **Encode categorical features**
   - Sex: label encoding (male = 1, female = 0)
   - Embarked: one-hot encoding (`Embarked_Q`, `Embarked_S`)
4. **Visualize outliers** with boxplots for Age, Fare, SibSp and Parch.
5. **Remove outliers** from Age and Fare using the IQR rule (891 rows -> 718 rows).
6. **Standardize** Age and Fare with `StandardScaler` (mean = 0, std = 1).
7. **Save** the result as `titanic_cleaned.csv`.

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python data_cleaning.py
```
Keep `Titanic-Dataset.csv` in the same folder as the script.

## Output Screenshots

**1. Data exploration (shape, head, info)**

![Explore](1_explore_data.png)

**2. Missing values and summary statistics**

![Missing](2_missing_and_summary.png)

**3. After cleaning, encoding, outlier removal and scaling**

![After cleaning](3_after_cleaning_encoding_outliers_scaling.png)

**4. Cleaned dataset preview**

![Cleaned](4_cleaned_data_preview.png)

**5. Boxplots before removing outliers**

![Before](5_boxplots_before.png)

**6. Boxplots after removing outliers (Age, Fare)**

![After](6_boxplots_after.png)

## Note
Removing outliers dropped about 19% of the rows. Very high Fares are genuine first-class tickets rather than errors, so in a real project the decision to delete them should be made carefully.
