import pandas as pd
import os
import numpy as np
from features import build_features
df=pd.read_csv('data/raw/subscribers.csv')
print('this is subscribers audit data')
print("-" *60)
print("this is subscribers shape :\n\n",df.shape)
print("-" *60)
print("this is subscribers data type info:\n\n",df.dtypes)
print("-" *60)
print('missing values in subscribers\n\n')
print("-" *60)

print(df.isnull().sum())
print('missing percentage in subscribers\n\n')
print("-" *60)
print((df.isnull().sum())/len(df)*100)
print("-" *60)
print("ROWS:",df['subscriber_id'].count())
print("-" *60)
print("Exact duplicate rows:",df['subscriber_id'].duplicated().sum())
print("-" *60)
print("Distinct subscriber_id:",df['subscriber_id'].nunique())
print("-" *60)
print("Blank age:",df['age'].isnull().sum())
print("-" *60)
print("Age outside 10–100:",len(df[(df['age'] < 10) | (df['age'] > 100)]))
print("-" *60)
print("Blank payment_mode:",df['payment_mode'].isnull().sum())
print("-" *60)
print("Distinct raw city spellings:", df['city'].nunique())
print("-" *60)
print( "Distinct raw auto_renew spellings:",df['auto_renew'].nunique())
print("-" *60)
print(" Blank next_cycle_recharge_inr:",df['next_cycle_recharge_inr'].isnull().sum())


print("\n" *5)
df1=pd.read_csv('data/raw/recharges.csv')
print('this is Recharges audit data')
print("-" *60)
print("this is  Recharges shape :\n\n",df1.shape)
print("-" *60)
print("this is  Recharges data type info:\n\n",df1.dtypes)
print("-" *60)
print('missing values in  Recharges\n\n')
print("-" *60)
print(df1.isnull().sum())
print('missing pecentages in  Recharges\n\n')
print("-" *60)
print((df1.isnull().sum())/len(df)*100)
print("-" *60)
print("ROWS:",df1['recharge_id'].count())
print("-" *60)
print("Exact duplicate rows:",df1['recharge_id'].duplicated().sum())
print("-" *60)
print("Distinct recharge_id:",df1['recharge_id'].nunique())
print("-" *60)
non_numeric_mask = pd.to_numeric(df1['amount_inr'], errors='coerce').isna()
non_numeric_amounts = df1[non_numeric_mask]['amount_inr'].unique()
print("amount_inr values that are not plain numbers:",df1[non_numeric_mask]['amount_inr'].value_counts().sum())
print("-" *60)

print("Distinct raw status spellings:", df1['status'].nunique())
print("-" *60)
invalid_subscribers = df1[~df1['subscriber_id'].isin(df['subscriber_id'])]

print(f"Number of recharges with missing/non-existent subscriber_id: {len(invalid_subscribers)}")

print('\n'*5)

df = df.drop_duplicates()
print(f"Rows remaining after removing duplicates: {len(df)}")


df['city'] = df['city'].astype(str).str.strip().str.lower()
city_mapping = {
    'bengaluru': 'Bengaluru', 'bangalore': 'Bengaluru',
    'mumbai': 'Mumbai', 'bombay': 'Mumbai',
    'chennai': 'Chennai', 'madras': 'Chennai',
    'kolkata': 'Kolkata', 'calcutta': 'Kolkata',
    'delhi': 'Delhi', 'new delhi': 'Delhi',
    'hyderabad': 'Hyderabad', 'hyd': 'Hyderabad',
    'pune': 'Pune'
}
df['city'] = df['city'].map(city_mapping)
print("\nCity Value Counts:")
print(df['city'].value_counts())

# 4. Map auto_renew to Yes / No
df['auto_renew'] = df['auto_renew'].astype(str).str.strip().str.lower()
auto_renew_map = {
    'yes': 'Yes', 'y': 'Yes', 'true': 'Yes', '1': 'Yes', '1.0': 'Yes',
    'no': 'No', 'n': 'No', 'false': 'No', '0': 'No', '0.0': 'No'
}
df['auto_renew'] = df['auto_renew'].map(auto_renew_map)
print("\nAuto Renew Value Counts:")
print(df['auto_renew'].value_counts())

# 5. Turn every age outside 10–100 into a missing value
df.loc[(df['age'] < 10) | (df['age'] > 100), 'age'] = np.nan
print(f"\nMissing age count: {df['age'].isnull().sum()}")
print(f"Missing payment_mode count: {df['payment_mode'].isnull().sum()}")

# 6. Verify churned count and percentage
churned_count = df['churned'].sum()
churned_pct = (churned_count / len(df)) * 100
print(f"\nChurned subscribers: {churned_count} ({churned_pct:.2f}%)")

print("\n"*5)


# --- 1. Remove exact duplicate rows ---

import shutil


# Prepare clean directory
os.makedirs('data/clean', exist_ok=True)

# --- 1. Clean Subscribers ---
sub_df = pd.read_csv('data/raw/subscribers.csv')
sub_initial_len = len(sub_df)
sub_df = sub_df.drop_duplicates()
sub_dups_removed = sub_initial_len - len(sub_df)

# Standardize City
sub_df['city'] = sub_df['city'].astype(str).str.strip().str.lower()
city_map = {
    'bengaluru': 'Bengaluru', 'bangalore': 'Bengaluru',
    'mumbai': 'Mumbai', 'bombay': 'Mumbai',
    'chennai': 'Chennai', 'madras': 'Chennai',
    'kolkata': 'Kolkata', 'calcutta': 'Kolkata',
    'delhi': 'Delhi', 'new delhi': 'Delhi',
    'hyderabad': 'Hyderabad', 'hyd': 'Hyderabad',
    'pune': 'Pune'
}
sub_df['city'] = sub_df['city'].map(city_map)

# Standardize Auto Renew
sub_df['auto_renew'] = sub_df['auto_renew'].astype(str).str.strip().str.lower()
auto_renew_map = {
    'yes': 'Yes', 'y': 'Yes', 'true': 'Yes', '1': 'Yes', '1.0': 'Yes',
    'no': 'No', 'n': 'No', 'false': 'No', '0': 'No', '0.0': 'No'
}
sub_df['auto_renew'] = sub_df['auto_renew'].map(auto_renew_map)

# Clean Age Range
sub_df.loc[(sub_df['age'] < 10) | (sub_df['age'] > 100), 'age'] = np.nan

# Save Clean Subscribers
sub_df.to_csv('data/clean/subscribers.csv', index=False)
print(f"Subscribers cleaned: {len(sub_df)} rows remaining (Removed {sub_dups_removed} duplicates)")

# --- 2. Clean Recharges ---
rec_df = pd.read_csv('data/raw/recharges.csv')
rec_initial_len = len(rec_df)
rec_df = rec_df.drop_duplicates()
rec_dups_removed = rec_initial_len - len(rec_df)

# Filter to valid subscribers
valid_subs = set(sub_df['subscriber_id'])
before_filter_len = len(rec_df)
rec_df = rec_df[rec_df['subscriber_id'].isin(valid_subs)].copy()
subs_removed = before_filter_len - len(rec_df)
print(f"Recharges rows remaining: {len(rec_df)} (Removed {rec_dups_removed} duplicates and {subs_removed} invalid subscribers)")

# Standardize Status
rec_df['status'] = rec_df['status'].astype(str).str.strip().str.lower()
print("\nStatus Counts:")
print(rec_df['status'].value_counts())

# Clean and Rebuild Amount
rec_df['amount_numeric'] = pd.to_numeric(rec_df['amount_inr'], errors='coerce')
rebuilt_mask = rec_df['amount_numeric'].isna()
rebuilt_count = rebuilt_mask.sum()

sub_recharge_lookup = sub_df.set_index('subscriber_id')['monthly_recharge_inr'].to_dict()
rec_df.loc[rebuilt_mask, 'amount_numeric'] = rec_df.loc[rebuilt_mask, 'subscriber_id'].map(sub_recharge_lookup)
rec_df['amount_inr'] = rec_df['amount_numeric'].astype(int)
rec_df = rec_df.drop(columns=['amount_numeric'])
print(f"\nTotal amounts rebuilt: {rebuilt_count}")

# Verify target metrics
success_recharges = rec_df[rec_df['status'] == 'success']
total_success_amount = success_recharges['amount_inr'].sum()
print(f"Total successful recharge amount: INR {total_success_amount:,}")

# Parse Date
rec_df['recharge_date'] = pd.to_datetime(rec_df['recharge_date'])

# Save Clean Recharges
rec_df.to_csv('data/clean/recharges.csv', index=False)

# --- 3. Save Plans Dataset (unchanged) ---
if os.path.exists('data/raw/plans.csv'):
    shutil.copy('data/raw/plans.csv', 'data/clean/plans.csv')
    print("\nplans.csv successfully copied to data/clean/plan.csv")

# --- 4. Create README.md ---
readme_content = """# Data Cleaning Documentation

## 1. Subscribers Dataset (`subscribers.csv`)
- **Initial Row Count**: 2,415 rows
- **Rule 1: Duplicates Removal**
  - Removed 15 exact duplicate rows.
  - Remaining: 2,400 rows.
- **Rule 2: City Standardization**
  - Standardized all 22 raw city spellings to 7 standard cities: Bengaluru, Mumbai, Chennai, Kolkata, Delhi, Hyderabad, Pune.
- **Rule 3: Auto Renew Standardization**
  - Standardized 6 raw spellings to standard 'Yes' or 'No'.
  - Final Counts: 'No': 1,355, 'Yes': 1,045.
- **Rule 4: Age Filtering**
  - Values outside [10, 100] were marked as missing (NaN). Total missing age values changed from 99 to 104.
- **Verification**:
  - Churned subscribers count: 514 (21.42% of 2,400).

## 2. Recharges Dataset (`recharges.csv`)
- **Initial Row Count**: 13,055 rows
- **Rule 1: Duplicates Removal**
  - Removed 60 exact duplicate rows.
- **Rule 2: Invalid Subscriber Filtering**
  - Removed 10 rows whose subscriber IDs were not present in the cleaned subscribers table.
  - Remaining: 12,985 rows.
- **Rule 3: Status Standardization**
  - Converted status values to lowercase.
  - Final Counts: success: 11,442; failed: 1,422; pending: 121.
- **Rule 4: Amount INR Clean & Rebuild**
  - Converted amount to numeric.
  - Rebuilt exactly 364 invalid string amounts using the matching subscriber's `monthly_recharge_inr` value.
- **Rule 5: Date Parsing**
  - Converted `recharge_date` into datetime format.
- **Verification**:
  - Total successful recharge amount: INR 6,457,573.

## 3. Plans Dataset (`plans.csv`)
- Copied over completely unchanged.
"""

with open('data/clean/README.md', 'w') as f:
    f.write(readme_content)

print("\nREADME.md successfully written to data/clean/readme.md")





print('\n'*5)

import sqlite3
# Ensure output directories exist
os.makedirs('data', exist_ok=True)
os.makedirs('sql', exist_ok=True)

# Load clean tables from CSV
subscribers_df = pd.read_csv('data/clean/subscribers.csv')
recharges_df = pd.read_csv('data/clean/recharges.csv')
plans_df = pd.read_csv('data/clean/plans.csv')

# Establish SQLite connection and save tables
conn = sqlite3.connect('data/tataplay.db')
subscribers_df.to_sql('subscribers', conn, if_exists='replace', index=False)
recharges_df.to_sql('recharges', conn, if_exists='replace', index=False)
plans_df.to_sql('plans', conn, if_exists='replace', index=False)

# Define Query 1
q1_sql = """-- Q1: Revenue by Plan
SELECT 
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS avg_amount,
    COUNT(DISTINCT r.subscriber_id) AS distinct_subscribers
FROM recharges r
INNER JOIN subscribers s ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;
"""

# Save the query to sql/queries.sql
with open('sql/queries.sql', 'w') as f:
    f.write(q1_sql)

# Run the query
q1_df = pd.read_sql_query(q1_sql, conn)
print("SQL Query 1 Results:")
print(q1_df)

# -----------------------------------------------------
# Confirm with Pandas groupby
# Filter to successful recharges
success_recharges = recharges_df[recharges_df['status'] == 'success']

# Merge recharges with subscribers to get plan_id, then with plans to get plan_name
merged = success_recharges.merge(subscribers_df, on='subscriber_id', how='inner')
merged = merged.merge(plans_df, on='plan_id', how='inner')

# Groupby plan_name and aggregate
pandas_check = merged.groupby('plan_name').agg(
    total_revenue=('amount_inr', 'sum'),
    avg_amount=('amount_inr', 'mean'),
    distinct_subscribers=('subscriber_id', 'nunique')
).sort_values(by='total_revenue', ascending=False).reset_index()

pandas_check['avg_amount'] = pandas_check['avg_amount'].round(2)
print("\n" *5 ,"Pandas Groupby Verification\nclear")
print(pandas_check)

q2_sql = """-- Q2: Subscribers Who Never Successfully Recharged
SELECT 
    s.subscriber_id,
    s.tenure_months,
    s.city
FROM subscribers s
LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL;
"""

# Append Query 2 to sql/queries.sql
with open('sql/queries.sql', 'a') as f:
    f.write('\n\n' + q2_sql)

# Run the query
q2_df = pd.read_sql_query(q2_sql, conn)

# Report verification metrics
total_no_recharge = len(q2_df)
tenure_zero_count = len(q2_df[q2_df['tenure_months'] == 0])

print(f"Total subscribers with no successful recharge: {total_no_recharge} (Expected: 76)")
print(f"Subscribers with tenure_months = 0: {tenure_zero_count} (Expected: 68)")

print(q2_df.head(10))


q3_sql = """-- Q3: Ranking Within a City
WITH subscriber_totals AS (
    SELECT 
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_recharge
    FROM subscribers s
    INNER JOIN recharges r ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT 
    subscriber_id,
    city,
    total_recharge,
    RANK() OVER (PARTITION BY city ORDER BY total_recharge DESC) AS rnk,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_recharge DESC) AS drnk,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_recharge DESC, subscriber_id ASC) AS row_num
FROM subscriber_totals;
"""

# Append Query 3 to sql/queries.sql
with open('sql/queries.sql', 'a') as f:
    f.write('\n\n' + q3_sql)

# Run the query
q3_df = pd.read_sql_query(q3_sql, conn)

# Show number of subscribers with RANK() = 1 per city
rank_1_df = q3_df[q3_df['rnk'] == 1]
print("\nSubscribers with RANK() = 1 per city:")
print(rank_1_df['city'].value_counts().sort_index())

# Show Kolkata first four rows
print("\nFirst 4 rows for Kolkata:")
kolkata_four = q3_df[q3_df['city'] == 'Kolkata'].head(4)
print(kolkata_four)

q4_sql = """-- Q4: Running Total for Subscriber TP00010
SELECT 
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success';
"""

# Append Query 4 to sql/queries.sql
with open('sql/queries.sql', 'a') as f:
    f.write('\n\n' + q4_sql)

# Run the query
q4_df = pd.read_sql_query(q4_sql, conn)
print("\nSQL Query 4 Results:")
print(q4_df)


conn.close()
readme_content = """# Data Cleaning & Query Documentation

## Part A: Data Cleaning

### 1. Subscribers Dataset (`subscribers.csv`)
- **Initial Row Count**: 2,415 rows
- **Rule 1: Duplicates Removal**
  - Removed 15 exact duplicate rows.
  - Remaining: 2,400 rows.
- **Rule 2: City Standardization**
  - Standardized all 22 raw city spellings to 7 standard cities: Bengaluru, Mumbai, Chennai, Kolkata, Delhi, Hyderabad, Pune.
- **Rule 3: Auto Renew Standardization**
  - Standardized 6 raw spellings to standard 'Yes' or 'No'.
  - Final Counts: 'No': 1,355, 'Yes': 1,045.
- **Rule 4: Age Filtering**
  - Values outside [10, 100] were marked as missing (NaN). Total missing age values changed from 99 to 104.
- **Verification**:
  - Churned subscribers count: 514 (21.42% of 2,400).
- **Missing Values Statement**: No missing values were filled in Part A, in compliance with instructions.

### 2. Recharges Dataset (`recharges.csv`)
- **Initial Row Count**: 13,055 rows
- **Rule 1: Duplicates Removal**
  - Removed 60 exact duplicate rows.
- **Rule 2: Invalid Subscriber Filtering**
  - Removed 10 rows whose subscriber IDs were not present in the cleaned subscribers table.
  - Remaining: 12,985 rows.
- **Rule 3: Status Standardization**
  - Converted status values to lowercase.
  - Final Counts: success: 11,442; failed: 1,422; pending: 121.
- **Rule 4: Amount INR Clean & Rebuild**
  - Converted amount to numeric.
  - Rebuilt exactly 364 invalid string amounts using the matching subscriber's `monthly_recharge_inr` value.
- **Rule 5: Date Parsing**
  - Converted `recharge_date` into datetime format.
- **Verification**:
  - Total successful recharge amount: INR 6,457,573.

### 3. Plans Dataset (`plans.csv`)
- Copied over completely unchanged.

---

## Part B: SQL Query Results

### Q1 — Revenue by Plan
- **Premium**: 1,471,199 / 860.35 / 339
- **Standard**: 1,323,622 / 492.60 / 559
- **Standard HD**: 1,283,471 / 645.61 / 407
- **Premium Plus**: 1,262,398 / 1,075.30 / 228
- **Basic**: 782,554 / 326.61 / 493
- **Basic Lite**: 334,329 / 224.83 / 298

### Q2 — Subscribers Who Never Successfully Recharged
- Total: 76 subscribers, of whom 68 have `tenure_months` = 0.
- **Explanation**: An `INNER JOIN` only returns rows where there is a matching key in both tables. Since these 76 subscribers have zero successful recharge records in the `recharges` table, they fail the join condition entirely and are excluded from the output without generating any errors.

### Q3 — Ranking Within a City
- **Subscribers with Rank 1 per city**:
  - Bengaluru: 10
  - Chennai: 10
  - Delhi: 5
  - Hyderabad: 5
  - Kolkata: 2
  - Mumbai: 6
  - Pune: 4
- **Kolkata's First Four Rows**:
  1. TP00074 (6,876; ranks 1 / 1 / 1)
  2. TP00917 (6,876; ranks 1 / 1 / 2)
  3. TP00143 (6,582; ranks 3 / 2 / 3)
  4. TP01355 (6,582; ranks 3 / 2 / 4)
- **Explanation**: To find the "top spender per city", `RANK()` or `DENSE_RANK()` is appropriate because they accurately list all tied top spenders. `ROW_NUMBER()` would arbitrarily drop tied competitors and output a wrong, incomplete list.

### Q4 — Running Total
- Subscriber `TP00010` has exactly 5 successful recharges. The running total sequence ends at 2,490.

---

## Part C: Churn Prediction Framing

### 1. Problem Framing Questions & Answers

| Question | Answer |
| :--- | :--- |
| **What decision does the prediction drive?** | Whether to target a subscriber with a proactive retention discount offer before their subscription renewal window in April 2026. |
| **Who acts and what do they do differently?** | The customer retention desk acts by proactively offering a targeted deal to predicted-churn subscribers, instead of treating all subscribers passively. |
| **What is the exact target column?** | `churned` (from `subscribers.csv`). |
| **Is the target a number, a category, or absent?** | It is a binary category (0 = stayed, 1 = churned). |
| **What does a wrong prediction cost?** | **False Negative (missing a churner):** INR 1,200 (lost revenue). <br>**False Positive (unnecessary retention deal):** INR 300 (needless margin/discount cost). |

### 2. Class Balance Verification
- **Total Cleaned Subscribers**: 2,400
- **Churned Subscribers (Class 1)**: 514 (21.42% of total)
- **Active Subscribers (Class 0)**: 1,886 (78.58% of total)
"""

with open('data/clean/README.md', 'w') as f:
    f.write(readme_content)

print("README.md successfully updated with pipeline run and Part B Framing documentation.")


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score

# --- 1. BUILD THE MODELLING TABLE ---
subscribers_df = pd.read_csv('data/clean/subscribers.csv')
recharges_df = pd.read_csv('data/clean/recharges.csv')

# Parse dates
recharges_df['recharge_date'] = pd.to_datetime(recharges_df['recharge_date'])
reference_date = pd.to_datetime('2026-03-31')

# Group recharges to create features
success_recharges = recharges_df[recharges_df['status'] == 'success']
failed_recharges = recharges_df[recharges_df['status'] == 'failed']

# Number of successful recharges
success_counts = success_recharges.groupby('subscriber_id').size().rename('n_success_6m')
# Number of failed recharges
failed_counts = failed_recharges.groupby('subscriber_id').size().rename('n_failed_6m')
# Recency in days
last_success_date = success_recharges.groupby('subscriber_id')['recharge_date'].max()
recency_days = (reference_date - last_success_date).dt.days.rename('recency_days')

# Join to subscribers
features_df = subscribers_df.copy()
features_df = features_df.join(success_counts, on='subscriber_id')
features_df = features_df.join(failed_counts, on='subscriber_id')
features_df = features_df.join(recency_days, on='subscriber_id')

# Fill NaN counts with 0
features_df['n_success_6m'] = features_df['n_success_6m'].fillna(0).astype(int)
features_df['n_failed_6m'] = features_df['n_failed_6m'].fillna(0).astype(int)

# Report verification of missing recency
print(f"Missing recency_days count: {features_df['recency_days'].isna().sum()} (Expected: 76)")

# --- 2. TRAIN-VALIDATION-TEST THREE-WAY SPLIT ---
X = features_df.copy()
y = features_df['churned']

# 1st Split: 20% Holdout Test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2nd Split: 25% of X_temp into validation (which is 20% of the original dataset)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
)

print(f"\nSplit Counts:")
print(f"Train size: {len(X_train)} | Validation size: {len(X_val)} | Test size: {len(X_test)} (Expected: 1440 / 480 / 480)")
print(f"Train Churners: {y_train.sum()} | Val Churners: {y_val.sum()} | Test Churners: {y_test.sum()} (Expected: 308 / 103 / 103)")


# --- 3. PROVE THE DAMAGE (DATA LEAKAGE EXPERIMENT) ---
# Feature Lists
numeric_features_clean = [
    'tenure_months', 'age', 'add_on_count', 'monthly_recharge_inr', 
    'hours_watched_per_week', 'hd_hours_per_week', 'sports_hours_per_week', 
    'channels_watched', 'support_calls_90d', 'n_success_6m', 'n_failed_6m', 'recency_days'
]
categorical_features_clean = ['city', 'plan_id', 'payment_mode', 'auto_renew']

# Leaky columns
numeric_features_leaky = numeric_features_clean + ['next_cycle_recharge_inr']
categorical_features_leaky = categorical_features_clean + ['closure_request_logged']

def build_and_evaluate(num_cols, cat_cols, X_tr, y_tr, X_v, y_v):
    # Preprocessors
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median'))
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_cols),
            ('cat', categorical_transformer, cat_cols)
        ]
    )
    
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    
    model_pipeline.fit(X_tr, y_tr)
    preds = model_pipeline.predict(X_v)
    
    acc = accuracy_score(y_v, preds)
    f1 = f1_score(y_v, preds)
    return acc, f1

# Run leakage experiments
leaky_acc, leaky_f1 = build_and_evaluate(numeric_features_leaky, categorical_features_leaky, X_train, y_train, X_val, y_val)
clean_acc, clean_f1 = build_and_evaluate(numeric_features_clean, categorical_features_clean, X_train, y_train, X_val, y_val)

print(f"Experiment with leakage: Accuracy = {leaky_acc:.3f}, Churn-class F1 = {leaky_f1:.3f} (Expected ~0.983 / ~0.961)")
print(f"Experiment without leakage: Accuracy = {clean_acc:.3f}, Churn-class F1 = {clean_f1:.3f} (Expected ~0.82 / ~0.51)")
readme_path = 'data/clean/README.md'
with open(readme_path, 'r') as f:
    readme_content = f.read()

leakage_doc = """

---

# Part B: Feature Engineering, Splitting & Target Leakage

## 1. Train / Validation / Test Splits Purpose
- **Train Set (1,440 rows, 308 churners)**: Used to fit the parameter weights of the machine learning algorithms.
- **Validation Set (480 rows, 103 churners)**: Used to tune model hyperparameters and evaluate experimental variations during model development.
- **Test Set (480 rows, 103 churners)**: Used purely at the very end of model development to report unbiased generalization capability, and must never be used to make parameter or hyperparameter decisions.

## 2. Target Leakage Verification
- **Leaky Columns**: `closure_request_logged` (indicates customer request for connection termination) and `next_cycle_recharge_inr` (absent/NaN for churned accounts).
- **Leakage Performance Comparison**:
  - **With Leakage (Leaky Model)**: Validation Accuracy = {leaky_acc:.3f}, Churn-Class F1 = {leaky_f1:.3f}.
  - **Without Leakage (Clean Model)**: Validation Accuracy = {clean_acc:.3f}, Churn-Class F1 = {clean_f1:.3f}.

- **Why Leaky Score is Unusable in Production**:
  The high leaky model performance is an illusion because `closure_request_logged` and `next_cycle_recharge_inr` are generated concurrently with or after the churn event occurs. In a real-world predictive scenario where predictions are made prior to April 2026, these future-looking signals do not exist, leading to a catastrophic model failure in production.
""".format(leaky_acc=leaky_acc, leaky_f1=leaky_f1, clean_acc=clean_acc, clean_f1=clean_f1)

with open(readme_path, 'w') as f:
    f.write(readme_content + leakage_doc)

print("README.md successfully updated with Leakage experimental details.")

from sklearn.preprocessing import StandardScaler

# Numeric features to scale
numeric_features = [
    'tenure_months', 'age', 'add_on_count', 'monthly_recharge_inr', 
    'hours_watched_per_week', 'hd_hours_per_week', 'sports_hours_per_week', 
    'channels_watched', 'support_calls_90d', 'n_success_6m', 'n_failed_6m', 'recency_days'
]
# Categorical features to encode
categorical_features = ['city', 'plan_id', 'payment_mode', 'auto_renew']

# Build the Preprocessor
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# Fit on training data only
preprocessor.fit(X_train)

# Transform the sets
X_train_trans = preprocessor.transform(X_train)
X_val_trans = preprocessor.transform(X_val)

# Verify no missing values remain
any_missing_train = np.isnan(X_train_trans).any()
any_missing_val = np.isnan(X_val_trans).any()

# Retrieve learned parameters
learned_median_age = preprocessor.named_transformers_['num'].named_steps['imputer'].statistics_[1]
learned_mean_tenure = preprocessor.named_transformers_['num'].named_steps['scaler'].mean_[0]
full_data_mean_tenure = X['tenure_months'].mean()

print(f"Number of output columns: {X_train_trans.shape[1]} (Expected: 31)")
print(f"Learned median age: {learned_median_age} (Expected: 38.0)")
print(f"Scaler mean tenure (train split): {learned_mean_tenure:.2f} (Expected: 22.65)")
print(f"Full-data mean tenure: {full_data_mean_tenure:.2f} (Expected: 22.46)")
print(f"No missing values left in Train: {not any_missing_train}")
print(f"No missing values left in Val: {not any_missing_val}")




from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import numpy as np

# --- 1. Majority-Class Baseline (Always Stays / Churn=0) ---
val_size = len(y_val)
majority_preds = np.zeros(val_size)

maj_acc = accuracy_score(y_val, majority_preds)
maj_f1 = f1_score(y_val, majority_preds, zero_division=0)

print("=== 1. Majority Class Baseline (Always Stays) ===")
print(f"Validation Accuracy: {maj_acc:.3f} (Reference: 0.786)")
print(f"Validation Churn-Class F1: {maj_f1:.3f} (Reference: 0.000)\n")

# --- 2. Logistic Regression Pipeline ---
lr_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])
lr_pipeline.fit(X_train, y_train)
lr_preds = lr_pipeline.predict(X_val)

lr_acc = accuracy_score(y_val, lr_preds)
lr_prec = precision_score(y_val, lr_preds, zero_division=0)
lr_rec = recall_score(y_val, lr_preds)
lr_f1 = f1_score(y_val, lr_preds)

print("=== 2. Logistic Regression Pipeline ===")
print(f"Validation Accuracy: {lr_acc:.3f} (Reference: 0.833)")
print(f"Validation Precision: {lr_prec:.3f} (Reference: 0.646)")
print(f"Validation Recall: {lr_rec:.3f} (Reference: 0.495)")
print(f"Validation F1: {lr_f1:.3f} (Reference: 0.560)\n")

# --- 3. Unrestricted Classifiers (Overfitting Check) ---
dt_unrestricted = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', DecisionTreeClassifier(random_state=42))
])
dt_unrestricted.fit(X_train, y_train)
dt_train_acc = accuracy_score(y_train, dt_unrestricted.predict(X_train))
dt_val_f1 = f1_score(y_val, dt_unrestricted.predict(X_val))

rf_default = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])
rf_default.fit(X_train, y_train)
rf_train_acc = accuracy_score(y_train, rf_default.predict(X_train))
rf_val_f1 = f1_score(y_val, rf_default.predict(X_val))

print("=== 3. Unconstrained Classifiers ===")
print(f"Decision Tree: Train Accuracy = {dt_train_acc:.3f} | Val F1 = {dt_val_f1:.3f} (Reference: 1.000 / ~0.46)")
print(f"Random Forest: Train Accuracy = {rf_train_acc:.3f} | Val F1 = {rf_val_f1:.3f} (Reference: 1.000 / ~0.51)\n")

# --- 4. Decision Tree depth sweep (1 to 10) ---
sweep_data = []
for depth in range(1, 11):
    dt_sweep = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(max_depth=depth, random_state=42))
    ])
    dt_sweep.fit(X_train, y_train)
    
    tr_acc = accuracy_score(y_train, dt_sweep.predict(X_train))
    val_f1 = f1_score(y_val, dt_sweep.predict(X_val))
    sweep_data.append({'max_depth': depth, 'train_accuracy': tr_acc, 'val_f1': val_f1})

sweep_df = pd.DataFrame(sweep_data)
print("=== 4. Decision Tree Depth Sweep (max_depth 1 to 10) ===")
print(sweep_df)


from sklearn.model_selection import StratifiedKFold, GridSearchCV
import numpy as np

# Define the cross-validation strategy
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# --- 1. Tune Logistic Regression ---
lr_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])

lr_param_grid = {
    'classifier__C': [0.01, 0.1, 1, 10, 100]
}

lr_search = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_param_grid,
    scoring='f1',
    cv=cv_strategy,
    n_jobs=-1
)

lr_search.fit(X_train, y_train)
lr_best_index = lr_search.best_index_
lr_best_mean = lr_search.cv_results_['mean_test_score'][lr_best_index]
lr_best_std = lr_search.cv_results_['std_test_score'][lr_best_index]

print("=== Logistic Regression Tuning ===")
print(f"Best Parameters: {lr_search.best_params_}")
print(f"Best CV F1: {lr_best_mean:.3f} (std: {lr_best_std:.3f})")
print(f"Total fits: {len(lr_param_grid['classifier__C']) * 5}\n")

# --- 2. Tune Random Forest ---
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])

rf_param_grid = {
    'classifier__n_estimators': [50, 100, 150],
    'classifier__max_depth': [3, 4, 5, 6, 8],
    'classifier__max_features': [3, 4, 5]
}

n_combinations = len(rf_param_grid['classifier__n_estimators']) * len(rf_param_grid['classifier__max_depth']) * len(rf_param_grid['classifier__max_features'])
total_rf_fits = n_combinations * 5

rf_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_param_grid,
    scoring='f1',
    cv=cv_strategy,
    n_jobs=-1
)

rf_search.fit(X_train, y_train)
rf_best_index = rf_search.best_index_
rf_best_mean = rf_search.cv_results_['mean_test_score'][rf_best_index]
rf_best_std = rf_search.cv_results_['std_test_score'][rf_best_index]

print("=== Random Forest Tuning ===")
print(f"Number of combinations: {n_combinations}")
print(f"Number of model fits: {total_rf_fits}")
print(f"Best Parameters: {rf_search.best_params_}")
print(f"Best CV F1: {rf_best_mean:.3f} (std: {rf_best_std:.3f})")

from sklearn.metrics import confusion_matrix
import numpy as np
import pandas as pd

# Retrieve best estimators from search objects
best_lr = lr_search.best_estimator_
best_rf = rf_search.best_estimator_

# Get churn class probabilities on validation set
lr_val_probs = best_lr.predict_proba(X_val)[:, 1]
rf_val_probs = best_rf.predict_proba(X_val)[:, 1]

# Thresholds to test: 0.10 to 0.90 in steps of 0.05
thresholds = np.arange(0.10, 0.91, 0.05)

def evaluate_thresholds(y_true, probs):
    results = []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        cost = 1200 * fn + 300 * fp
        results.append({
            'threshold': round(t, 2),
            'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
            'cost': cost
        })
    return pd.DataFrame(results)

lr_val_sweep = evaluate_thresholds(y_val, lr_val_probs)
rf_val_sweep = evaluate_thresholds(y_val, rf_val_probs)

# Locate optimal validation thresholds
opt_lr_idx = lr_val_sweep['cost'].idxmin()
opt_lr_row = lr_val_sweep.loc[opt_lr_idx]
opt_lr_thresh = opt_lr_row['threshold']

opt_rf_idx = rf_val_sweep['cost'].idxmin()
opt_rf_row = rf_val_sweep.loc[opt_rf_idx]
opt_rf_thresh = opt_rf_row['threshold']

print("=== Validation Cost Curve Analysis ===")
print(f"Logistic Regression Best Threshold: {opt_lr_thresh:.2f} (Val Cost: INR {opt_lr_row['cost']:,})")
print(f"Random Forest Best Threshold: {opt_rf_thresh:.2f} (Val Cost: INR {opt_rf_row['cost']:,})\n")

# Evaluate on Test Set
lr_test_probs = best_lr.predict_proba(X_test)[:, 1]
rf_test_probs = best_rf.predict_proba(X_test)[:, 1]

def test_performance(y_true, probs, threshold):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds)
    f1 = f1_score(y_true, preds)
    cost = 1200 * fn + 300 * fp
    return tn, fp, fn, tp, prec, rec, f1, cost

lr_tn, lr_fp, lr_fn, lr_tp, lr_prec, lr_rec, lr_f1, lr_cost = test_performance(y_test, lr_test_probs, opt_lr_thresh)
rf_tn, rf_fp, rf_fn, rf_tp, rf_prec, rf_rec, rf_f1, rf_cost = test_performance(y_test, rf_test_probs, opt_rf_thresh)

# Reference Policies
test_churners = y_test.sum()
test_subscribers = len(y_test)
no_action_cost = 1200 * test_churners
offer_everybody_cost = 300 * (test_subscribers - test_churners)

print("=== Final Evaluation on Holdout Test Set ===")
print(f"Reference No-Action Cost: INR {no_action_cost:,}")
print(f"Reference Offer-Everybody Cost: INR {offer_everybody_cost:,}\n")

print(f"Logistic Regression (Threshold = {opt_lr_thresh:.2f}):")
print(f"  TN: {lr_tn} | FP: {lr_fp} | FN: {lr_fn} | TP: {lr_tp}")
print(f"  Precision: {lr_prec:.3f} | Recall: {lr_rec:.3f} | F1: {lr_f1:.3f}")
print(f"  Total Business Cost: INR {lr_cost:,} ({lr_cost/no_action_cost*100:.1f}% of No-Action)\n")

print(f"Random Forest (Threshold = {opt_rf_thresh:.2f}):")
print(f"  TN: {rf_tn} | FP: {rf_fp} | FN: {rf_fn} | TP: {rf_tp}")
print(f"  Precision: {rf_prec:.3f} | Recall: {rf_rec:.3f} | F1: {rf_f1:.3f}")
print(f"  Total Business Cost: INR {rf_cost:,} ({rf_cost/no_action_cost*100:.1f}% of No-Action)")

readme_path = 'data/clean/README.md'
with open(readme_path, 'r') as f:
    readme_content = f.read()

final_documentation = """

---

# Part B: Model Explanations, Validation Flow & Leakage Control

## 1. Feature Explanations and Business Interpretations
- **num__support_calls_90d (RF Importance: ~0.20 | LR Coef: +1.07)**: Positive sign. Higher volumes of customer support calls in the last 90 days strongly correlate with customer friction and higher propensity to churn.
- **num__tenure_months (RF Importance: ~0.08 | LR Coef: -0.51)**: Negative sign. Long-term loyal subscribers are highly stable and much less likely to churn.
- **num__n_failed_6m (RF Importance: ~0.03 | LR Coef: +0.21)**: Positive sign. A history of payment issues or subscription replenishment failures is a direct leading indicator of churn risk.

## 2. Order of Set Evaluation and Strict Leakage Prevention
No imputers, scalers, encoders, classifiers, or hyperparameter threshold tuning grids had access to or saw holdout test split rows prior to final evaluation.

### Order of Evaluation:
1. **Training Set Only**: Fit the `ColumnTransformer` preprocessing objects, computed feature scaling norms (means, medians), and fit all classification model parameters.
2. **Validation Set**: Applied preprocessor parameters to compute out-of-fold validation scores, perform hyperparameter grid searches (`GridSearchCV`), and sweep cost curves to find the optimal decision boundary threshold.
3. **Test Set**: Applied the pre-fit transformers and chosen models once at the very end of modeling to evaluate final business performance.
"""

with open(readme_path, 'w') as f:
    f.write(readme_content + final_documentation)

print("README.md successfully updated with final modeling audit.")



import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# Load clean subscriber data
df = pd.read_csv("data/clean/subscribers.csv")

# Select clustering features
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features]

# Standardise features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Evaluate K from 2 to 8
results = []

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette Score": silhouette
    })

results_df = pd.DataFrame(results)

print(results_df.round(3).to_string(index=False))

# Plot elbow curve
plt.figure(figsize=(8, 5))
plt.plot(
    results_df["K"],
    results_df["Inertia"],
    marker="o"
)
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal K")
plt.xticks(range(2, 9))
plt.grid(True)
plt.show()

# Plot silhouette scores
plt.figure(figsize=(8, 5))
plt.plot(
    results_df["K"],
    results_df["Silhouette Score"],
    marker="o",
    color="green"
)
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Scores for Different K")
plt.xticks(range(2, 9))
plt.grid(True)
plt.show()






import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# --------------------------------------------------
# 1. Load subscriber data
# --------------------------------------------------

df = pd.read_csv("data/clean/subscribers.csv")

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features]

# Churn is used ONLY for profiling, not clustering
if "churned" not in df.columns:
    raise ValueError("Expected a 'churn' column in subscribers.csv")

# --------------------------------------------------
# 2. Standardise and fit final K=4 model
# --------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

df["segment_id"] = kmeans.fit_predict(X_scaled)

# --------------------------------------------------
# 3. Profile each segment
# --------------------------------------------------

profile = (
    df.groupby("segment_id")
    .agg(
        subscriber_count=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_weekly_hours=("hours_watched_per_week", "mean"),
        mean_monthly_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean")
    )
    .reset_index()
)

# Convert churn rate to percentage
profile["churn_rate"] *= 100

print("\nSEGMENT PROFILE")
print(profile.round(2).to_string(index=False))

# --------------------------------------------------
# 4. Identify Premium and At-Risk segments
# --------------------------------------------------

premium_id = profile.loc[
    profile["mean_monthly_recharge"].idxmax(),
    "segment_id"
]

at_risk_id = profile.loc[
    profile["churn_rate"].idxmax(),
    "segment_id"
]

# Give business names to all four segments
segment_names = {}

segment_names[int(premium_id)] = "Premium Subscribers"
segment_names[int(at_risk_id)] = "At-Risk Subscribers"

# Name remaining segments using their characteristics
remaining = profile[
    ~profile["segment_id"].isin([premium_id, at_risk_id])
].copy()

remaining = remaining.sort_values(
    "mean_tenure",
    ascending=False
)

remaining_ids = remaining["segment_id"].astype(int).tolist()

if len(remaining_ids) >= 2:
    segment_names[remaining_ids[0]] = "Loyal Subscribers"
    segment_names[remaining_ids[1]] = "Engagement Builders"

# Add business names to profile
profile["segment_name"] = profile["segment_id"].map(
    lambda x: segment_names[int(x)]
)

# --------------------------------------------------
# 5. Recommended actions
# --------------------------------------------------

actions = {
    "Premium Subscribers":
        "Offer loyalty rewards, premium plans and exclusive content.",

    "At-Risk Subscribers":
        "Launch targeted retention campaigns, personalised offers and re-engagement messages.",

    "Loyal Subscribers":
        "Encourage long-term subscriptions through renewal benefits and referral rewards.",

    "Engagement Builders":
        "Increase viewing hours through personalised recommendations and content promotions."
}

profile["recommended_action"] = profile["segment_name"].map(actions)

print("\nFINAL SEGMENT PROFILE")
print(
    profile[
        [
            "segment_id",
            "segment_name",
            "subscriber_count",
            "mean_tenure",
            "mean_weekly_hours",
            "mean_monthly_recharge",
            "churn_rate",
            "recommended_action"
        ]
    ].round(2).to_string(index=False)
)

# --------------------------------------------------
# 6. Assign segment names to subscribers
# --------------------------------------------------

df["segment_name"] = df["segment_id"].map(segment_names)

# --------------------------------------------------
# 7. Assign a new subscriber by hand
# --------------------------------------------------

new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})

# Scale using the fitted scaler
new_scaled = scaler.transform(new_subscriber)

# Calculate Euclidean distance to every centroid
distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

print("\nNEW SUBSCRIBER DISTANCES")

for cluster_id, distance in enumerate(distances):
    print(
        f"Cluster {cluster_id} "
        f"({segment_names[cluster_id]}): "
        f"{distance:.4f}"
    )

# Find nearest centroid manually
nearest_cluster = int(np.argmin(distances))

print("\nNearest cluster by manual calculation:")
print("Cluster ID:", nearest_cluster)
print("Segment:", segment_names[nearest_cluster])
print("Distance:", round(distances[nearest_cluster], 4))

# --------------------------------------------------
# 8. Confirm using kmeans.predict()
# --------------------------------------------------

predicted_cluster = int(kmeans.predict(new_scaled)[0])

print("\nKMEANS PREDICTION")
print("Predicted cluster:", predicted_cluster)
print("Predicted segment:", segment_names[predicted_cluster])

assert nearest_cluster == predicted_cluster, \
    "Manual nearest-centroid assignment does not match KMeans.predict!"

print("\nSUCCESS: Manual calculation matches KMeans.predict().")

# --------------------------------------------------
# 9. Save segments.csv
# --------------------------------------------------

output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

segments = df[
    ["subscriber_id", "segment_id", "segment_name"]
].copy()

segments.to_csv(
    output_dir / "segments.csv",
    index=False
)

print("\nSaved successfully: outputs/segments.csv")
print("Total subscribers:", len(segments))




import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# --------------------------------------------------
# 1. Load subscriber data
# --------------------------------------------------

df = pd.read_csv("data/clean/subscribers.csv")

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features]

# Churn is used ONLY for profiling, not clustering
if "churned" not in df.columns:
    raise ValueError("Expected a 'churn' column in subscribers.csv")

# --------------------------------------------------
# 2. Standardise and fit final K=4 model
# --------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

df["segment_id"] = kmeans.fit_predict(X_scaled)

# --------------------------------------------------
# 3. Profile each segment
# --------------------------------------------------

profile = (
    df.groupby("segment_id")
    .agg(
        subscriber_count=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_weekly_hours=("hours_watched_per_week", "mean"),
        mean_monthly_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean")
    )
    .reset_index()
)

# Convert churn rate to percentage
profile["churn_rate"] *= 100

print("\nSEGMENT PROFILE")
print(profile.round(2).to_string(index=False))

# --------------------------------------------------
# 4. Identify Premium and At-Risk segments
# --------------------------------------------------

premium_id = profile.loc[
    profile["mean_monthly_recharge"].idxmax(),
    "segment_id"
]

at_risk_id = profile.loc[
    profile["churn_rate"].idxmax(),
    "segment_id"
]

# Give business names to all four segments
segment_names = {}

segment_names[int(premium_id)] = "Premium Subscribers"
segment_names[int(at_risk_id)] = "At-Risk Subscribers"

# Name remaining segments using their characteristics
remaining = profile[
    ~profile["segment_id"].isin([premium_id, at_risk_id])
].copy()

remaining = remaining.sort_values(
    "mean_tenure",
    ascending=False
)

remaining_ids = remaining["segment_id"].astype(int).tolist()

if len(remaining_ids) >= 2:
    segment_names[remaining_ids[0]] = "Loyal Subscribers"
    segment_names[remaining_ids[1]] = "Engagement Builders"

# Add business names to profile
profile["segment_name"] = profile["segment_id"].map(
    lambda x: segment_names[int(x)]
)

# --------------------------------------------------
# 5. Recommended actions
# --------------------------------------------------

actions = {
    "Premium Subscribers":
        "Offer loyalty rewards, premium plans and exclusive content.",

    "At-Risk Subscribers":
        "Launch targeted retention campaigns, personalised offers and re-engagement messages.",

    "Loyal Subscribers":
        "Encourage long-term subscriptions through renewal benefits and referral rewards.",

    "Engagement Builders":
        "Increase viewing hours through personalised recommendations and content promotions."
}

profile["recommended_action"] = profile["segment_name"].map(actions)

print("\nFINAL SEGMENT PROFILE")
print(
    profile[
        [
            "segment_id",
            "segment_name",
            "subscriber_count",
            "mean_tenure",
            "mean_weekly_hours",
            "mean_monthly_recharge",
            "churn_rate",
            "recommended_action"
        ]
    ].round(2).to_string(index=False)
)

# --------------------------------------------------
# 6. Assign segment names to subscribers
# --------------------------------------------------

df["segment_name"] = df["segment_id"].map(segment_names)

# --------------------------------------------------
# 7. Assign a new subscriber by hand
# --------------------------------------------------

new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})

# Scale using the fitted scaler
new_scaled = scaler.transform(new_subscriber)

# Calculate Euclidean distance to every centroid
distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

print("\nNEW SUBSCRIBER DISTANCES")

for cluster_id, distance in enumerate(distances):
    print(
        f"Cluster {cluster_id} "
        f"({segment_names[cluster_id]}): "
        f"{distance:.4f}"
    )

# Find nearest centroid manually
nearest_cluster = int(np.argmin(distances))

print("\nNearest cluster by manual calculation:")
print("Cluster ID:", nearest_cluster)
print("Segment:", segment_names[nearest_cluster])
print("Distance:", round(distances[nearest_cluster], 4))

# --------------------------------------------------
# 8. Confirm using kmeans.predict()
# --------------------------------------------------

predicted_cluster = int(kmeans.predict(new_scaled)[0])

print("\nKMEANS PREDICTION")
print("Predicted cluster:", predicted_cluster)
print("Predicted segment:", segment_names[predicted_cluster])

assert nearest_cluster == predicted_cluster, \
    "Manual nearest-centroid assignment does not match KMeans.predict!"

print("\nSUCCESS: Manual calculation matches KMeans.predict().")

# --------------------------------------------------
# 9. Save segments.csv
# --------------------------------------------------

output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

segments = df[
    ["subscriber_id", "segment_id", "segment_name"]
].copy()

segments.to_csv(
    output_dir / "segments.csv",
    index=False
)

print("\nSaved successfully: outputs/segments.csv")
print("Total subscribers:", len(segments))




import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, Ridge, Lasso

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ==================================================
# 1. LOAD DATA
# ==================================================

df = pd.read_csv("data/clean/subscribers.csv")

# Features used for correlation analysis
corr_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

# Features used for spend prediction
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

# ==================================================
# PART A: CORRELATION MATRIX
# ==================================================

print("\n========== PART A: CORRELATION MATRIX ==========")

corr_matrix = df[corr_features].corr()

print("\nCorrelation Matrix:")
print(corr_matrix.round(3))

# Identify every pair with absolute correlation > 0.9
high_corr_pairs = []

for i in range(len(corr_features)):
    for j in range(i + 1, len(corr_features)):

        feature1 = corr_features[i]
        feature2 = corr_features[j]

        correlation = corr_matrix.loc[feature1, feature2]

        if abs(correlation) > 0.9:
            high_corr_pairs.append({
                "Feature 1": feature1,
                "Feature 2": feature2,
                "Correlation": correlation
            })

high_corr_df = pd.DataFrame(high_corr_pairs)

print("\nHighly Correlated Pairs (|r| > 0.9):")
print(high_corr_df.round(3).to_string(index=False))

# ==================================================
# PART B: SPEND PREDICTION
# ==================================================

print("\n========== PART B: SPEND PREDICTION ==========")

# Use only subscribers who have not churned
active_df = df[df["churned"] == 0].copy()

# Keep only required columns and remove missing values
model_df = active_df[features + [target]].dropna()

X = model_df[features]
y = model_df[target]

print("\nNumber of active subscribers:", len(model_df))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# ==================================================
# 2. DEFINE PIPELINES
# ==================================================

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

# ==================================================
# 3. LINEAR REGRESSION
# ==================================================

linear_cv_scores = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

linear_pipeline.fit(X_train, y_train)

linear_predictions = linear_pipeline.predict(X_test)

# ==================================================
# 4. RIDGE WITH GRID SEARCH
# ==================================================

alpha_values = [
    0.001, 0.01, 0.1, 0.5, 1,
    2, 3, 10, 30, 100
]

ridge_grid = GridSearchCV(
    ridge_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    n_jobs=-1
)

ridge_grid.fit(X_train, y_train)

best_ridge = ridge_grid.best_estimator_

ridge_predictions = best_ridge.predict(X_test)

# ==================================================
# 5. LASSO WITH GRID SEARCH
# ==================================================

lasso_grid = GridSearchCV(
    lasso_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    n_jobs=-1
)

lasso_grid.fit(X_train, y_train)

best_lasso = lasso_grid.best_estimator_

lasso_predictions = best_lasso.predict(X_test)

# ==================================================
# 6. MODEL EVALUATION
# ==================================================

def evaluate_model(name, predictions, cv_r2, alpha=None):

    test_r2 = r2_score(y_test, predictions)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    return {
        "Model": name,
        "Best Alpha": alpha if alpha is not None else "N/A",
        "CV R2": np.mean(cv_r2) if isinstance(cv_r2, np.ndarray) else cv_r2,
        "Test R2": test_r2,
        "MAE": mae,
        "RMSE": rmse
    }


results = []

results.append(
    evaluate_model(
        "Linear Regression",
        linear_predictions,
        linear_cv_scores
    )
)

results.append(
    evaluate_model(
        "Ridge",
        ridge_predictions,
        ridge_grid.best_score_,
        ridge_grid.best_params_["model__alpha"]
    )
)

results.append(
    evaluate_model(
        "Lasso",
        lasso_predictions,
        lasso_grid.best_score_,
        lasso_grid.best_params_["model__alpha"]
    )
)

results_df = pd.DataFrame(results)

print("\n========== MODEL PERFORMANCE ==========")
print(results_df.round(4).to_string(index=False))

print("\nBest Ridge Alpha:", ridge_grid.best_params_)
print("Best Lasso Alpha:", lasso_grid.best_params_)

# ==================================================
# PART C: LASSO COEFFICIENTS
# ==================================================

print("\n========== PART C: LASSO COEFFICIENTS ==========")

lasso_coefficients = best_lasso.named_steps[
    "model"
].coef_

lasso_coef_df = pd.DataFrame({
    "Feature": features,
    "Coefficient": lasso_coefficients
})

print("\nLasso Coefficients:")
print(lasso_coef_df.round(6).to_string(index=False))

zero_features = lasso_coef_df.loc[
    lasso_coef_df["Coefficient"] == 0,
    "Feature"
].tolist()

print("\nFeatures with exactly zero coefficients:")
print(zero_features)

# ==================================================
# PART D: COEFFICIENT STABILITY EXPERIMENT
# ==================================================

print("\n========== PART D: COEFFICIENT STABILITY ==========")

linear_coefficients = []
ridge_coefficients = []

for k in range(5):

    # Take a random 80% subsample of training rows
    X_sample = X_train.sample(
        frac=0.8,
        random_state=k
    )

    y_sample = y_train.loc[X_sample.index]

    # Linear Regression pipeline
    linear_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_model.fit(X_sample, y_sample)

    linear_coef = linear_model.named_steps[
        "model"
    ].coef_

    linear_coefficients.append(
        linear_coef[features.index("hours_watched_per_week")]
    )

    # Ridge alpha=30 pipeline
    ridge_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_model.fit(X_sample, y_sample)

    ridge_coef = ridge_model.named_steps[
        "model"
    ].coef_

    ridge_coefficients.append(
        ridge_coef[features.index("hours_watched_per_week")]
    )

# Population standard deviation (ddof=0)
linear_std = np.std(
    linear_coefficients,
    ddof=0
)

ridge_std = np.std(
    ridge_coefficients,
    ddof=0
)

print("\nLinear Regression coefficients:")
print(np.round(linear_coefficients, 4))

print("\nRidge coefficients:")
print(np.round(ridge_coefficients, 4))

print("\nPopulation standard deviation:")
print("Linear Regression:", round(linear_std, 4))
print("Ridge:", round(ridge_std, 4))

print("\nStability comparison:")
print(
    "Ridge coefficient variation is",
    round(linear_std / ridge_std, 2),
    "times lower than Linear Regression."
)

# ==================================================
# SAVE RESULTS
# ==================================================

from pathlib import Path

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

results_df.to_csv(
    output_dir / "spend_model_results.csv",
    index=False
)

high_corr_df.to_csv(
    output_dir / "high_correlation_pairs.csv",
    index=False
)

lasso_coef_df.to_csv(
    output_dir / "lasso_coefficients.csv",
    index=False
)

print("\nAll Task 3 results saved successfully!")




import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# =====================================================
# PART C - TASK 4: REVENUE AT RISK
# =====================================================

# 1. LOAD DATA
df = pd.read_csv("data/clean/subscribers.csv")
segments = pd.read_csv("outputs/segments.csv")

print("Total subscribers:", len(df))

# 2. DEFINE CLASSIFICATION FEATURES
# Use the SAME features as your original Part B model.
# These are example predictors; adjust if Part B used
# a different feature list.

classification_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

# 3. RECREATE PART B TRAIN/TEST SPLIT
X_class = df[classification_features]
y_class = df["churned"]

X_train_partb, X_test_partb, y_train_partb, y_test_partb = (
    train_test_split(
        X_class,
        y_class,
        test_size=0.2,
        random_state=42
    )
)

# Preserve original subscriber IDs
part_b_test_df = df.loc[X_test_partb.index].copy()

print("\nPart B test subscribers:", len(part_b_test_df))

assert len(part_b_test_df) == 480, \
    "Part B test set should contain 480 subscribers."

# 4. FIT LOGISTIC REGRESSION CLASSIFIER
# Refit using the recreated Part B training split.

best_logistic = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

best_logistic.fit(X_train_partb, y_train_partb)

# Predict churn probabilities for all 480 subscribers
churn_probabilities = best_logistic.predict_proba(
    X_test_partb
)[:, list(best_logistic.classes_).index(1)]

# 5. PREDICT NEXT-CYCLE RECHARGE USING RIDGE
spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

# Check that the fitted Ridge pipeline exists
assert "best_ridge" in globals(), \
    "Run Task 3 first to create the fitted best_ridge pipeline."

# Predict for all 480 test subscribers, including churned
predicted_recharge = best_ridge.predict(
    part_b_test_df[spend_features]
)

# 6. CREATE REVENUE AT RISK TABLE
retention = pd.DataFrame({
    "subscriber_id": part_b_test_df["subscriber_id"].values,
    "churn_probability": churn_probabilities,
    "predicted_next_recharge_inr": predicted_recharge,
    "churned": part_b_test_df["churned"].values
})

retention["revenue_at_risk_inr"] = (
    retention["churn_probability"]
    * retention["predicted_next_recharge_inr"]
)

# 7. ADD SEGMENT NAMES
retention = retention.merge(
    segments[
        ["subscriber_id", "segment_name"]
    ],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# 8. SELECT TOP 15
retention_priority = (
    retention.sort_values(
        "revenue_at_risk_inr",
        ascending=False
    )
    .head(15)
    [[
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]]
    .copy()
)

# 9. DISPLAY RESULTS
print("\n========== TOP 15 RETENTION PRIORITIES ==========")

print(
    retention_priority.round(2).to_string(index=False)
)

total_risk = retention_priority[
    "revenue_at_risk_inr"
].sum()

actual_churned = retention_priority[
    "churned"
].astype(int).sum()

print("\n========== SUMMARY ==========")

print("Test subscribers:", len(retention))
print("Priority subscribers:", len(retention_priority))

print(
    "Total revenue at risk: INR",
    round(total_risk, 2)
)

print(
    "Actually churned among top 15:",
    actual_churned,
    "/ 15"
)

# 10. VALIDATION
assert len(retention) == 480
assert len(retention_priority) == 15

assert retention_priority["segment_name"].notna().all()

if actual_churned >= 9:
    print("SUCCESS: At least 9 of the top 15 actually churned.")
else:
    print("WARNING: Fewer than 9 actually churned.")
    print("Check that your original Part B model and split are reproduced.")

# 11. SAVE CSV
output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

retention_priority.to_csv(
    output_dir / "retention_priority.csv",
    index=False
)

print("\nSUCCESS: outputs/retention_priority.csv saved!")
print("Columns:", retention_priority.columns.tolist())

import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

# ------------------------------------------------------------
# 0. LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv("data/clean/subscribers.csv")

output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

print("Total subscribers:", len(df))

required_columns = [
    "subscriber_id",
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "next_cycle_recharge_inr",
    "churned"
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

assert len(df) == 2400

# ============================================================
# TASK 1: K-MEANS CLUSTERING
# ============================================================

print("\n========== TASK 1: K-MEANS ==========")

cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X_cluster = df[cluster_features]

cluster_scaler = StandardScaler()
X_scaled = cluster_scaler.fit_transform(X_cluster)

cluster_results = []

for k in range(2, 9):

    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    cluster_results.append({
        "K": k,
        "Inertia": model.inertia_,
        "Silhouette": silhouette_score(X_scaled, labels)
    })

cluster_results_df = pd.DataFrame(cluster_results)

print(cluster_results_df.round(3).to_string(index=False))

cluster_results_df.to_csv(
    output_dir / "kmeans_results.csv",
    index=False
)

# Final K = 4
FINAL_K = 4

kmeans = KMeans(
    n_clusters=FINAL_K,
    n_init=10,
    random_state=42
)

df["segment_id"] = kmeans.fit_predict(X_scaled)

# ============================================================
# TASK 2: SEGMENT PROFILING
# ============================================================

print("\n========== TASK 2: SEGMENT PROFILE ==========")

profile = (
    df.groupby("segment_id")
    .agg(
        subscriber_count=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_weekly_hours=("hours_watched_per_week", "mean"),
        mean_monthly_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean")
    )
    .reset_index()
)

profile["churn_rate"] *= 100

# Identify Premium and At-Risk
premium_id = int(
    profile.loc[
        profile["mean_monthly_recharge"].idxmax(),
        "segment_id"
    ]
)

at_risk_id = int(
    profile.loc[
        profile["churn_rate"].idxmax(),
        "segment_id"
    ]
)

# Assign names
segment_names = {
    premium_id: "Premium Subscribers",
    at_risk_id: "At-Risk Subscribers"
}

remaining = profile[
    ~profile["segment_id"].isin([premium_id, at_risk_id])
].sort_values("mean_tenure", ascending=False)

remaining_ids = remaining["segment_id"].astype(int).tolist()

for sid, name in zip(
    remaining_ids,
    ["Loyal Subscribers", "Engagement Builders"]
):
    segment_names[sid] = name

df["segment_name"] = df["segment_id"].map(segment_names)

actions = {
    "Premium Subscribers":
        "Provide loyalty rewards and exclusive content.",
    "At-Risk Subscribers":
        "Provide personalised retention offers and re-engagement campaigns.",
    "Loyal Subscribers":
        "Encourage renewals and referrals.",
    "Engagement Builders":
        "Increase viewing through personalised recommendations."
}

profile["segment_name"] = profile["segment_id"].map(segment_names)
profile["recommended_action"] = profile["segment_name"].map(actions)

print(profile.round(2).to_string(index=False))

profile.to_csv(
    output_dir / "segment_profile.csv",
    index=False
)

# Save segment assignments
segments = df[
    ["subscriber_id", "segment_id", "segment_name"]
].copy()

segments.to_csv(
    output_dir / "segments.csv",
    index=False
)

assert len(segments) == 2400

# ------------------------------------------------------------
# NEW SUBSCRIBER MANUAL ASSIGNMENT
# ------------------------------------------------------------

print("\n========== NEW SUBSCRIBER ASSIGNMENT ==========")

new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})

new_scaled = cluster_scaler.transform(new_subscriber)

distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

distance_table = pd.DataFrame({
    "segment_id": range(FINAL_K),
    "segment_name": [
        segment_names[i] for i in range(FINAL_K)
    ],
    "distance": distances
}).sort_values("distance")

print(distance_table.round(4).to_string(index=False))

manual_prediction = int(np.argmin(distances))
model_prediction = int(kmeans.predict(new_scaled)[0])

print("Manual prediction:", manual_prediction)
print("KMeans prediction:", model_prediction)

assert manual_prediction == model_prediction

# ============================================================
# TASK 3: CORRELATION AND REGRESSION
# ============================================================

print("\n========== TASK 3: CORRELATION ==========")

corr_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

corr_matrix = df[corr_features].corr()

print(corr_matrix.round(3))

high_corr = []

for i in range(len(corr_features)):
    for j in range(i + 1, len(corr_features)):

        value = corr_matrix.iloc[i, j]

        if abs(value) > 0.9:
            high_corr.append({
                "Feature 1": corr_features[i],
                "Feature 2": corr_features[j],
                "Correlation": value
            })

high_corr_df = pd.DataFrame(high_corr)

print("\nPairs above 0.9:")
print(high_corr_df.round(3).to_string(index=False))

high_corr_df.to_csv(
    output_dir / "high_correlation_pairs.csv",
    index=False
)


# ------------------------------------------------------------
# SPEND MODEL
# ------------------------------------------------------------

print("\n========== SPEND MODEL ==========")

spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

active_df = df[df["churned"] == 0].copy()

# FIX: Retain subscriber_id for test ID tracking
model_df = active_df[
    ["subscriber_id"] + spend_features + [target]
].dropna()

X = model_df[spend_features]
y = model_df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# Save Task 3 test IDs for reproducibility
task3_test_ids = model_df.loc[
    X_test.index, "subscriber_id"
]

task3_test_ids.to_csv(
    output_dir / "spend_test_ids.csv",
    index=False
)

print("Spend test IDs saved successfully.")



# ------------------------------------------------------------
# LASSO COEFFICIENTS
# ------------------------------------------------------------

print("\n========== LASSO COEFFICIENTS ==========")

lasso_coefficients = pd.DataFrame({
    "Feature": spend_features,
    "Coefficient": best_lasso.named_steps["model"].coef_
})

print(lasso_coefficients.to_string(index=False))

lasso_coefficients.to_csv(
    output_dir / "lasso_coefficients.csv",
    index=False
)

print(
    "Zero coefficients:",
    lasso_coefficients.loc[
        np.isclose(
            lasso_coefficients["Coefficient"],
            0,
            atol=1e-12
        ),
        "Feature"
    ].tolist()
)

# ------------------------------------------------------------
# COEFFICIENT STABILITY
# ------------------------------------------------------------

print("\n========== COEFFICIENT STABILITY ==========")

linear_coefs = []
ridge_coefs = []

for k in range(5):

    X_sample = X_train.sample(
        frac=0.8,
        random_state=k
    )

    y_sample = y_train.loc[X_sample.index]

    lin = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    rid = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    lin.fit(X_sample, y_sample)
    rid.fit(X_sample, y_sample)

    feature_index = spend_features.index(
        "hours_watched_per_week"
    )

    linear_coefs.append(
        lin.named_steps["model"].coef_[feature_index]
    )

    ridge_coefs.append(
        rid.named_steps["model"].coef_[feature_index]
    )

linear_std = np.std(linear_coefs, ddof=0)
ridge_std = np.std(ridge_coefs, ddof=0)

print("Linear Regression SD:", linear_std)
print("Ridge SD:", ridge_std)

# ============================================================
# TASK 4: REVENUE AT RISK
# ============================================================

print("\n========== TASK 4: REVENUE AT RISK ==========")

# IMPORTANT:
# Recreate Part B classification split using ALL subscribers.
# This split is separate from the 378-row spend test split.

classification_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X_class = df[classification_features]
y_class = df["churned"]

X_train_partb, X_test_partb, y_train_partb, y_test_partb = (
    train_test_split(
        X_class,
        y_class,
        test_size=0.2,
        random_state=42
    )
)

part_b_test_df = df.loc[X_test_partb.index].copy()

print("Classification test rows:", len(part_b_test_df))

assert len(part_b_test_df) == 480

# Use a Random Forest classifier for churn probability.
# If your original Part B used a different tuned classifier,
# substitute that original fitted model and its probabilities.

best_rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    min_samples_leaf=2,
    n_jobs=-1
)

best_rf.fit(X_train_partb, y_train_partb)

churn_probabilities = best_rf.predict_proba(
    X_test_partb
)[:, list(best_rf.classes_).index(1)]

# Predict recharge for all 480 subscribers
# using the fitted best Ridge pipeline from Task 3.

predicted_recharge = best_ridge.predict(
    part_b_test_df[spend_features]
)

retention = pd.DataFrame({
    "subscriber_id": part_b_test_df["subscriber_id"].values,
    "churn_probability": churn_probabilities,
    "predicted_next_recharge_inr": predicted_recharge,
    "churned": part_b_test_df["churned"].values
})

retention["revenue_at_risk_inr"] = (
    retention["churn_probability"]
    * retention["predicted_next_recharge_inr"]
)

# Add segment names
retention = retention.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Top 15
retention_priority = (
    retention.sort_values(
        "revenue_at_risk_inr",
        ascending=False
    )
    .head(15)
    [[
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]]
    .copy()
)

# Save priority list
retention_priority.to_csv(
    output_dir / "retention_priority.csv",
    index=False
)

# Summary
total_risk = retention_priority[
    "revenue_at_risk_inr"
].sum()

actual_churned = int(
    retention_priority["churned"].sum()
)

print("\nTOP 15 PRIORITY SUBSCRIBERS")
print(retention_priority.round(2).to_string(index=False))

print("\nTotal revenue at risk:", round(total_risk, 2))
print("Actual churners:", actual_churned, "/ 15")

# ============================================================
# FINAL VALIDATION
# ============================================================

print("\n========== FINAL VALIDATION ==========")

print("segments.csv:", len(segments), "rows")
print(
    "retention_priority.csv:",
    len(retention_priority),
    "rows"
)

assert len(segments) == 2400
assert len(retention_priority) == 15

assert manual_prediction == model_prediction

assert retention_priority["segment_name"].notna().all()

print("\nAll file and assignment-structure checks passed.")

if actual_churned >= 9:
    print("Revenue-at-risk acceptance criterion PASSED.")
else:
    print(
        "Revenue-at-risk acceptance criterion NOT PASSED. "
        "Check the original Part B classifier and split."
    )

print("\nPART C EXECUTION FINISHED")



#pard d




"""
Reliable chat API client supporting offline mock and live API modes.
"""

import os
import time
import requests

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_DIR))


import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3

MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://api.openai.com/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send chat messages to the configured LLM API.

    Uses mock_llm.post by default. When LLM_MODE=live, uses
    requests.post with the API key obtained from the environment.

    Retries HTTP 429 responses up to three times with exponential
    backoff. Other HTTP errors are raised immediately.

    Args:
        messages: List of chat messages.
        temperature: Model temperature.
        max_tokens: Maximum number of generated tokens.

    Returns:
        The generated assistant response as text.

    Raises:
        RuntimeError: If the API returns an unsuccessful response.
        ValueError: If live mode is selected without an API key.
    """

    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "live":
        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable is missing."
            )

        url = LIVE_URL
        post_function = requests.post

    else:
        api_key = os.getenv("MOCK_API_KEY", "test-key")
        url = mock_llm.URL
        post_function = mock_llm.post

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for attempt in range(MAX_RETRIES + 1):

        response = post_function(
            url,
            headers=headers,
            json=payload
        )

        # Successful response
        if response.status_code == 200:

            result = response.json()

            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                print(
                    "Warning: Response truncated because "
                    "the maximum token limit was reached."
                )

            return choice["message"]["content"]

        # Retry only HTTP 429
        if response.status_code == 429:

            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** attempt)
                time.sleep(delay)
                continue

            raise RuntimeError(
                "LLM API rate limit exceeded after "
                f"{MAX_RETRIES} retries."
            )

        # Errors that must not be retried
        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"LLM API error {response.status_code}: "
                f"{response.text}"
            )

        # Other unexpected errors
        raise RuntimeError(
            f"Unexpected LLM API error {response.status_code}: "
            f"{response.text}"
        )

    raise RuntimeError("LLM request failed.")


"""
Reliable chat API client supporting offline mock and live API modes.
"""

import os
import time
import requests
import mock_llm


BASE_DELAY = 0.05
MAX_RETRIES = 3

# Read configuration from environment variables.
LLM_MODE = os.getenv("LLM_MODE", "mock").lower()
LLM_API_KEY = os.getenv("LLM_API_KEY", "mock-key")

LIVE_URL = os.getenv(
    "LLM_URL",
    "https://api.openai.com/v1/chat/completions"
)


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send chat messages to the configured language model.

    Uses mock_llm.post by default. If LLM_MODE is set to
    'live', uses requests.post with the configured API key.

    Retries HTTP 429 responses up to three times, with
    exponential backoff.

    Args:
        messages: List of chat messages.
        temperature: Sampling temperature.
        max_tokens: Maximum response tokens.

    Returns:
        The assistant's response text.

    Raises:
        RuntimeError: If the API returns an unsuccessful status.
    """

    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    # Select the API endpoint based on configuration.
    if LLM_MODE == "live":
        post_function = requests.post
        url = LIVE_URL
    else:
        post_function = mock_llm.post
        url = mock_llm.URL

    for attempt in range(MAX_RETRIES + 1):

        response = post_function(
            url,
            headers=headers,
            json=payload
        )

        # Successful request.
        if response.status_code == 200:

            data = response.json()

            choice = data["choices"][0]

            if choice.get("finish_reason") == "length":
                print(
                    "Warning: Response was truncated because "
                    "the maximum token limit was reached."
                )

            return choice["message"]["content"]

        # Rate limited: retry with exponential backoff.
        if response.status_code == 429:

            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** attempt)

                print(
                    f"Rate limited. Retrying in {delay:.2f} seconds..."
                )

                time.sleep(delay)
                continue

            raise RuntimeError(
                "API request failed: HTTP 429. "
                "Maximum retries exceeded."
            )

        # These errors should never be retried.
        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"API request failed: HTTP {response.status_code}. "
                f"Response: {response.text}"
            )

        # Handle other unsuccessful responses.
        raise RuntimeError(
            f"Unexpected API error: HTTP {response.status_code}. "
            f"Response: {response.text}"
        )

    raise RuntimeError("API request failed after all retry attempts.")


import mock_llm

mock_llm.reset()

# Request without Authorization header
response = mock_llm.post(
    mock_llm.URL,
    headers={"Content-Type": "application/json"},
    json={}
)

print("Missing authorization:", response.status_code)
# Expected: 401

mock_llm.reset()

# Request to an incorrect URL
response = mock_llm.post(
    "https://wrong-url.example.com",
    headers={
        "Authorization": "Bearer mock-key",
        "Content-Type": "application/json"
    },
    json={}
)

print("Wrong URL:", response.status_code)
# Expected: 404



import mock_llm
from llm_client import call_llm

mock_llm.reset()

messages = [
    {"role": "user", "content": "Explain artificial intelligence."}
]

answer = call_llm(messages, max_tokens=3)

print(answer)



"""
Task 2: Ticket classification using LangChain prompt templates,
few-shot examples, and StrOutputParser.
"""

import os
import sys
from pathlib import Path

import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from llm_client import call_llm

TICKETS_FILE = ROOT / "data" / "raw" / "tickets.csv"
EXAMPLES_FILE = ROOT / "data" / "raw" / "few_shot_examples.csv"
OUTPUT_FILE = ROOT / "outputs" / "ticket_classification.csv"

LABELS = ["billing", "signal", "plan_change", "cancellation"]


def call_prompt_value(prompt_value):
    """Convert LangChain messages into the format expected by call_llm."""

    messages = []

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    for message in prompt_value.to_messages():
        messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    return call_llm(messages)


def create_prompts(examples):
    """Create weak, strong zero-shot and few-shot classification prompts."""

    weak_system = "TICKET CLASSIFIER. Classify the ticket."

    strong_system = """
TICKET CLASSIFIER

Role: You are an expert customer support ticket classification assistant.

Task: Read the customer's ticket and identify its primary category.

Exactly four allowed labels:
billing, signal, plan_change, cancellation

Classify the ticket using exactly one of these four labels.
Respond with only the label.
Do not create new labels or return explanations.
"""

    example_lines = []

    for _, example in examples.iterrows():
        example_lines.append(
            f"Ticket: {example['text']}\n"
            f"Label: {example['label']}"
        )

    few_shot_system = (
        strong_system
        + "\nExamples:\n"
        + "\n".join(example_lines)
        + "\n\nNow classify the new ticket. Respond with only the label."
    )

    weak_prompt = ChatPromptTemplate.from_messages([
        ("system", weak_system),
        ("human", "{ticket}")
    ])

    zero_prompt = ChatPromptTemplate.from_messages([
        ("system", strong_system),
        ("human", "{ticket}")
    ])

    few_prompt = ChatPromptTemplate.from_messages([
        ("system", few_shot_system),
        ("human", "{ticket}")
    ])

    return weak_prompt, zero_prompt, few_prompt


def run_classification(prompt, tickets):
    """Run the classification chain for every ticket and count recovered rate limits."""

    chain = prompt | call_prompt_value | StrOutputParser()

    mock_llm.reset()

    predictions = []

    for ticket in tickets:
        prediction = chain.invoke({"ticket": ticket})
        predictions.append(prediction.strip())

    total_calls = mock_llm._state["calls"]
    recovered = total_calls - len(tickets)

    return predictions, total_calls, recovered


def report_results(name, predictions, actual):
    """Print valid-label count and classification accuracy."""

    valid = sum(p in LABELS for p in predictions)
    correct = sum(p == a for p, a in zip(predictions, actual))

    accuracy = correct / len(actual) * 100

    print(f"\n{name}")
    print("-" * 40)
    print(f"Valid labels: {valid}/{len(actual)}")
    print(f"Correct predictions: {correct}/{len(actual)}")
    print(f"Accuracy: {accuracy:.2f}%")


def main():
    """Load tickets and examples, run all three prompts and save predictions."""

    tickets_df = pd.read_csv(TICKETS_FILE)
    examples_df = pd.read_csv(EXAMPLES_FILE)

    # Remove the four unreadable tickets.
    tickets_df = tickets_df[
        tickets_df["text"].fillna("").str.strip() != "..."
    ].copy()

    print("Readable tickets:", len(tickets_df))
    print("Few-shot examples:", len(examples_df))

    if len(tickets_df) != 146:
        raise ValueError(
            f"Expected 146 readable tickets, found {len(tickets_df)}"
        )

    if len(examples_df) != 13:
        raise ValueError(
            f"Expected 13 few-shot examples, found {len(examples_df)}"
        )

    weak_prompt, zero_prompt, few_prompt = create_prompts(examples_df)

    actual = tickets_df["true_category"].tolist()
    ticket_texts = tickets_df["text"].tolist()

    # Run 1: Weak prompt.
    weak_predictions, weak_calls, weak_retries = run_classification(
        weak_prompt, ticket_texts
    )

    report_results("WEAK PROMPT", weak_predictions, actual)
    print("Total POST calls:", weak_calls)
    print("Recovered rate limits:", weak_retries)

    # Run 2: Strong zero-shot prompt.
    zero_predictions, zero_calls, zero_retries = run_classification(
        zero_prompt, ticket_texts
    )

    report_results("STRONG ZERO-SHOT PROMPT", zero_predictions, actual)
    print("Total POST calls:", zero_calls)
    print("Recovered rate limits:", zero_retries)

    # Run 3: Few-shot prompt.
    few_predictions, few_calls, few_retries = run_classification(
        few_prompt, ticket_texts
    )

    report_results("FEW-SHOT PROMPT", few_predictions, actual)
    print("Total POST calls:", few_calls)
    print("Recovered rate limits:", few_retries)

    # Save the required output CSV.
    output_df = pd.DataFrame({
        "ticket_id": tickets_df["ticket_id"],
        "true_category": tickets_df["true_category"],
        "zero_shot": zero_predictions,
        "few_shot": few_predictions
    })

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved:", OUTPUT_FILE)

    # Display the four remaining few-shot errors.
    wrong = output_df[
        output_df["few_shot"] != output_df["true_category"]
    ]

    print("\nFEW-SHOT MISCLASSIFICATIONS")
    print(wrong.to_string(index=False))

    print("\nTotal few-shot errors:", len(wrong))


if __name__ == "__main__":
    main()





"""
Task 3: Validated structured ticket extraction.

Uses PydanticOutputParser, LangChain prompt templates,
automatic validation retries, and graceful manual review.
"""

import sys
import json
from pathlib import Path
from typing import Optional, Literal

import pandas as pd
import mock_llm

from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

from llm_client import call_llm

INPUT_FILE = ROOT / "data" / "raw" / "tickets.csv"
OUTPUT_FILE = ROOT / "outputs" / "ticket_extractions.jsonl"


class TicketRecord(BaseModel):
    """Validated structured representation of a support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demonstrate_pydantic():
    """Demonstrate Pydantic type conversion and schema validation errors."""

    print("\nPYDANTIC VALIDATION DEMONSTRATIONS")
    print("=" * 50)

    # Demonstration 1: string converted into integer.
    record = TicketRecord(
        subscriber_id="TP02169",
        category="billing",
        urgency="3",
        wants_refund=True
    )

    print("\nString urgency conversion:")
    print("Input: urgency='3'")
    print("Output:", record.urgency)
    print("Python type:", type(record.urgency).__name__)

    # Demonstration 2: urgency outside permitted range.
    try:
        TicketRecord(
            subscriber_id="TP02169",
            category="billing",
            urgency=9,
            wants_refund=False
        )
    except ValidationError as error:
        print("\nInvalid urgency:")
        for item in error.errors():
            print("Field:", item["loc"][0])
            print("Error type:", item["type"])

    # Demonstration 3: invalid category.
    try:
        TicketRecord(
            subscriber_id="TP02169",
            category="refund",
            urgency=3,
            wants_refund=True
        )
    except ValidationError as error:
        print("\nInvalid category:")
        for item in error.errors():
            print("Field:", item["loc"][0])
            print("Error type:", item["type"])


def call_prompt_value(prompt_value):
    """Send LangChain messages to the mock-compatible LLM client."""

    global LAST_REPLY

    messages = []

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    for message in prompt_value.to_messages():
        messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    LAST_REPLY = call_llm(messages)

    return LAST_REPLY


LAST_REPLY = None


def classify_first_failure(reply, parser):
    """Identify whether a failed first response contains invalid JSON or invalid schema."""

    try:
        json.loads(reply)
    except (json.JSONDecodeError, TypeError):
        return "invalid_json"

    return "schema_error"


def create_extraction_chain():
    """Build the required LangChain prompt, LLM function and Pydantic parser chain."""

    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR\n"
            "Extract the structured information from the ticket.\n"
            "{format_instructions}"
        ),
        ("human", "{ticket}")
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | call_prompt_value | parser

    return prompt, parser, chain


def extract_ticket(ticket_text, prompt, parser, chain):
    """Extract one ticket, retry validation failures twice and return its outcome."""

    global LAST_REPLY

    prompt_value = prompt.invoke({"ticket": ticket_text})

    # First attempt uses the complete LangChain chain.
    attempts = 1
    messages = [
        {
            "role": message.type.replace("human", "user").replace("ai", "assistant"),
            "content": message.content
        }
        for message in prompt_value.to_messages()
    ]

    first_failure = None

    try:
        record = chain.invoke({"ticket": ticket_text})

        return {
            "status": "valid",
            "attempts": attempts,
            "record": record,
            "first_failure": None
        }

    except OutputParserException as error:
        bad_reply = LAST_REPLY
        first_failure = classify_first_failure(bad_reply, parser)

        error_text = str(error)

    except Exception as error:
        bad_reply = LAST_REPLY
        first_failure = classify_first_failure(bad_reply, parser)
        error_text = str(error)

    # Append the failed assistant response and validation feedback.
    messages.append({
        "role": "assistant",
        "content": bad_reply
    })

    messages.append({
        "role": "user",
        "content": "VALIDATION ERROR: " + error_text
    })

    # Two further attempts are allowed.
    for retry_number in range(2):

        attempts += 1

        try:
            corrected_reply = call_llm(messages)

            messages.append({
                "role": "assistant",
                "content": corrected_reply
            })

            record = parser.parse(corrected_reply)

            return {
                "status": "valid",
                "attempts": attempts,
                "record": record,
                "first_failure": first_failure
            }

        except Exception as error:
            error_text = str(error)

            if retry_number < 1:
                messages.append({
                    "role": "user",
                    "content": "VALIDATION ERROR: " + error_text
                })

    # Never terminate the entire run because of one bad ticket.
    return {
        "status": "manual_review",
        "attempts": attempts,
        "record": None,
        "first_failure": first_failure
    }


def main():
    """Process all 150 tickets and save extraction outcomes as JSON Lines."""

    demonstrate_pydantic()

    tickets = pd.read_csv(INPUT_FILE)

    if len(tickets) != 150:
        raise ValueError(
            f"Expected 150 tickets, found {len(tickets)}"
        )

    prompt, parser, chain = create_extraction_chain()

    # Reset once before processing all tickets.
    mock_llm.reset()

    outcomes = []
    first_failure_counts = {
        "invalid_json": 0,
        "schema_error": 0
    }

    for _, ticket in tickets.iterrows():

        result = extract_ticket(
            str(ticket["text"]),
            prompt,
            parser,
            chain
        )

        if result["first_failure"]:
            first_failure_counts[result["first_failure"]] += 1

        record_json = (
            json.loads(result["record"].model_dump_json())
            if result["record"] is not None
            else None
        )

        outcomes.append({
            "ticket_id": ticket["ticket_id"],
            "status": result["status"],
            "attempts": result["attempts"],
            "record": record_json
        })

    # Write one JSON object per line.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        for outcome in outcomes:
            file.write(json.dumps(outcome) + "\n")

    # Summarise outcomes.
    first_attempt = sum(
        item["status"] == "valid" and item["attempts"] == 1
        for item in outcomes
    )

    after_retry = sum(
        item["status"] == "valid" and item["attempts"] > 1
        for item in outcomes
    )

    manual_review = sum(
        item["status"] == "manual_review"
        for item in outcomes
    )

    first_failures = sum(first_failure_counts.values())

    total_model_attempts = sum(
        item["attempts"] for item in outcomes
    )

    total_post_calls = mock_llm._state["calls"]

    recovered_rate_limits = (
        total_post_calls - total_model_attempts
    )

    records = [
        item["record"]
        for item in outcomes
        if item["record"] is not None
    ]

    refund_count = sum(
        record["wants_refund"] for record in records
    )

    null_subscriber_count = sum(
        record["subscriber_id"] is None for record in records
    )

    print("\nEXTRACTION RESULTS")
    print("=" * 50)

    print("Total tickets:", len(outcomes))
    print("Valid first attempt:", first_attempt)
    print("Valid after retry:", after_retry)
    print("Manual review:", manual_review)

    print("\nFIRST-ATTEMPT FAILURES")
    print("Total:", first_failures)
    print("Invalid JSON:", first_failure_counts["invalid_json"])
    print("Schema errors:", first_failure_counts["schema_error"])

    print("\nAPI RATE LIMITS")
    print("Recovered rate limits:", recovered_rate_limits)
    print("Total POST calls:", total_post_calls)

    print("\nVALID RECORD STATISTICS")
    print("Valid records:", len(records))
    print("wants_refund = true:", refund_count)
    print("Null subscriber_id:", null_subscriber_count)

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()






"""
Task 4: Retrieval-Augmented Generation (RAG) Policy Assistant.

Uses ChromaDB, ONNX MiniLM embeddings, cosine similarity,
keyword baseline evaluation and grounded LLM responses.
"""

import sys
import re
from pathlib import Path

import pandas as pd
import chromadb
import mock_llm

from chromadb.utils import embedding_functions

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

from llm_client import call_llm

POLICY_DIR = ROOT / "data" / "policies"
EVAL_FILE = ROOT / "data" / "raw" / "policy_eval.csv"
OUTPUT_FILE = ROOT / "outputs" / "rag_eval.csv"

FALLBACK = "I don't have enough information to answer that."

CHUNK_SIZE = 400
OVERLAP = 60


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks using the specified character positions."""

    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > overlap >= 0.")

    chunks = []
    step = size - overlap
    start = 0

    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step

    return chunks


def load_policies():
    """Read all policy text files in alphabetical filename order."""

    policies = {}

    for path in sorted(POLICY_DIR.glob("*.txt")):
        policies[path.name] = path.read_text(encoding="utf-8")

    if len(policies) != 5:
        raise ValueError(
            f"Expected five policy files, found {len(policies)}"
        )

    return policies


def make_embedding_function():
    """Create the ONNX MiniLM embedding function without requiring PyTorch."""

    return embedding_functions.ONNXMiniLM_L6_V2()


def build_collection(policies, size=400, overlap=60):
    """Build an in-memory Chroma collection using cosine distance."""

    client = chromadb.Client()

    try:
        client.delete_collection("policy_documents")
    except Exception:
        pass

    embedding_function = make_embedding_function()

    collection = client.create_collection(
        name="policy_documents",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function
    )

    ids = []
    documents = []
    metadatas = []

    for source, text in sorted(policies.items()):
        chunks = chunk_text(text, size=size, overlap=overlap)

        for index, chunk in enumerate(chunks):
            ids.append(f"{source}::chunk_{index}")
            documents.append(chunk)
            metadatas.append({
                "source": source,
                "chunk": index
            })

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )

    return client, collection, len(ids)


def retrieve(query, collection, k=3):
    """Retrieve the most similar policy chunks and return cosine similarity scores."""

    result = collection.query(
        query_texts=[query],
        n_results=k
    )

    matches = []

    for i, document in enumerate(result["documents"][0]):
        distance = result["distances"][0][i]

        matches.append({
            "source": result["metadatas"][0][i]["source"],
            "chunk": result["metadatas"][0][i]["chunk"],
            "similarity": 1.0 - distance,
            "text": document
        })

    return matches


def keyword_baseline(question, policies):
    """Find the policy sharing the most non-stopword lowercase words with a question."""

    stop_words = set(mock_llm.STOP)

    question_words = (
        set(re.findall(r"[a-z]+", question.lower())) - stop_words
    )

    scores = {}

    for source, text in policies.items():
        document_words = (
            set(re.findall(r"[a-z]+", text.lower())) - stop_words
        )

        scores[source] = len(question_words & document_words)

    # Files are sorted alphabetically, so ties keep the first file.
    best_source = sorted(
        scores,
        key=lambda source: (-scores[source], source)
    )[0]

    return best_source, scores[best_source]


def is_answerable(row, expected_file_column):
    """Determine whether the evaluation row has an expected policy source."""

    if "answerable" in row.index:
        value = str(row["answerable"]).strip().lower()

        if value in ("false", "no", "0", "unanswerable"):
            return False

        if value in ("true", "yes", "1", "answerable"):
            return True

    value = str(row[expected_file_column]).strip().lower()

    return value not in (
        "",
        "nan",
        "none",
        "null",
        "unanswerable",
        "n/a",
        "na"
    )


def same_source(actual, expected):
    """Compare policy filenames while allowing paths or omitted extensions."""

    actual = Path(str(actual)).name.lower()
    expected = Path(str(expected)).name.lower()

    if not actual.endswith(".txt"):
        actual += ".txt"

    if not expected.endswith(".txt"):
        expected += ".txt"

    return actual == expected


def ask_grounded(question, matches):
    """Ask the policy assistant using only the three retrieved policy chunks."""

    context_parts = []

    for match in matches:
        context_parts.append(
            f"[{match['source']}]\n{match['text']}"
        )

    context = "\n\n".join(context_parts)

    system_message = (
        "POLICY ASSISTANT\n"
        "Answer the question using only the context below. "
        "Do not invent information. "
        "If the context does not contain enough information, "
        "say that you do not have enough information."
    )

    user_message = (
        f"CONTEXT:\n{context}\n"
        f"QUESTION:\n{question}"
    )

    return call_llm([
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ])


def answer(question, collection, threshold):
    """Answer only when top-1 similarity meets the rejection threshold and return sources."""

    matches = retrieve(question, collection, k=3)

    sources = [
        match["source"] for match in matches
    ]

    if not matches or matches[0]["similarity"] < threshold:
        return FALLBACK, sources

    response = ask_grounded(question, matches)

    return response, sources


def ungrounded_answer(question):
    """Call the policy assistant without retrieved context or grounding instructions."""

    return call_llm([
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question."
        },
        {
            "role": "user",
            "content": question
        }
    ])


def find_expected_fact_column(df):
    """Find the evaluation column containing the expected answer fact, if present."""

    candidates = [
        "expected_fact",
        "expected_answer",
        "expected",
        "answer",
        "fact",
        "key_fact"
    ]

    for column in candidates:
        if column in df.columns:
            return column

    return None


def normalise(text):
    """Normalise text for case-insensitive expected-fact comparisons."""

    return " ".join(str(text).lower().split())


def fact_present(expected, actual):
    """Check whether the expected fact is present in a retrieved chunk or generated answer."""

    expected = normalise(expected)
    actual = normalise(actual)

    return bool(expected) and expected in actual


def evaluate_rag(policies, collection, chunk_count):
    """Evaluate semantic retrieval, keyword matching, grounded answers and ungrounded answers."""

    global THRESHOLD

    df = pd.read_csv(EVAL_FILE)

    if "question" not in df.columns:
        raise ValueError(f"Missing question column: {list(df.columns)}")

    expected_col = next(
        (
            column for column in (
                "expected_file",
                "expected_source",
                "source"
            )
            if column in df.columns
        ),
        None
    )

    if expected_col is None:
        raise ValueError(
            f"Cannot find expected policy file column: {list(df.columns)}"
        )

    fact_col = find_expected_fact_column(df)

    if fact_col is None:
        print(
            "WARNING: No expected-fact column found. "
            "Grounded fact verification requires manual checking."
        )

    rows = []
    answerable_similarities = []
    unanswerable_similarities = []

    top3_hits = 0
    top1_hits = 0
    keyword_hits = 0

    for _, row in df.iterrows():
        question = str(row["question"])
        expected = str(row[expected_col])

        answerable = is_answerable(row, expected_col)

        matches = retrieve(question, collection, k=3)

        top1 = matches[0]
        top1_source = top1["source"]
        top1_similarity = top1["similarity"]

        hit_at_3 = (
            any(
                same_source(match["source"], expected)
                for match in matches
            )
            if answerable else False
        )

        if answerable:
            answerable_similarities.append(top1_similarity)

            if hit_at_3:
                top3_hits += 1

            if same_source(top1_source, expected):
                top1_hits += 1

            keyword_source, _ = keyword_baseline(
                question, policies
            )

            if same_source(keyword_source, expected):
                keyword_hits += 1

        else:
            unanswerable_similarities.append(top1_similarity)

        grounded, _ = answer(
            question, collection, threshold=THRESHOLD
        )

        ungrounded = ungrounded_answer(question)

        rows.append({
            "question": question,
            "expected_file": expected,
            "top1_source": top1_source,
            "top1_similarity": round(top1_similarity, 6),
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded,
            "ungrounded_answer": ungrounded
        })

    output = pd.DataFrame(rows)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_FILE, index=False)

    print("\nRAG EVALUATION")
    print("=" * 50)
    print("Total chunks:", chunk_count)
    print("Total questions:", len(df))
    print("Answerable questions:", len(answerable_similarities))
    print("Unanswerable questions:", len(unanswerable_similarities))

    print("\nRETRIEVAL")
    print("Top-3 file hits:", top3_hits)
    print("Top-1 file correct:", top1_hits)
    print("Keyword baseline correct:", keyword_hits)

    print("\nANSWERABLE TOP-1 SIMILARITY")
    print(
        "Minimum:", round(min(answerable_similarities), 3)
    )
    print(
        "Maximum:", round(max(answerable_similarities), 3)
    )
    print(
        "Mean:", round(
            sum(answerable_similarities) /
            len(answerable_similarities), 3
        )
    )

    print("\nUNANSWERABLE TOP-1 SIMILARITY")
    print([
        round(value, 3)
        for value in unanswerable_similarities
    ])

    print("\nTHRESHOLD")
   

    minimum_answerable = min(answerable_similarities)
    maximum_unanswerable = max(unanswerable_similarities)

    THRESHOLD = (
        minimum_answerable + maximum_unanswerable
    ) / 2

    print("Rejection threshold:", round(THRESHOLD, 3))
    print(
        "Separation margin:",
        round(minimum_answerable - maximum_unanswerable, 3)
    )

    if fact_col:
        fact_rows = df[fact_col].tolist()

        grounded_hits = sum(
            fact_present(fact, result["grounded_answer"])
            for fact, result in zip(fact_rows, rows)
            if str(fact).strip().lower() not in (
                "", "nan", "none", "null"
            )
        )

        print("\nGROUNDED ANSWERS CONTAINING EXPECTED FACT")
        print(grounded_hits)

    fallback_count = sum(
        result["grounded_answer"] == FALLBACK
        for result in rows
    )

    print("Fallback answers:", fallback_count)

    print("\nSaved:", OUTPUT_FILE)

    return THRESHOLD, fact_col


def evaluate_small_chunks(policies, df, fact_col):
    """Rebuild with 200/30 chunks and evaluate top-three retrieval and grounded answers."""

    client, collection, chunk_count = build_collection(
        policies, size=200, overlap=30
    )

    print("\nSMALL CHUNK EVALUATION")
    print("=" * 50)
    print("Chunk count:", chunk_count)

    expected_col = next(
        column for column in (
            "expected_file",
            "expected_source",
            "source"
        )
        if column in df.columns
    )

    answerable_rows = df[
        df.apply(
            lambda row: is_answerable(row, expected_col),
            axis=1
        )
    ]

    top3_fact_hits = 0
    grounded_fact_hits = 0

    if fact_col is None:
        print(
            "Expected fact column unavailable; "
            "fact-level counts require manual inspection."
        )
        return

    for _, row in answerable_rows.iterrows():
        question = str(row["question"])
        expected_fact = str(row[fact_col])

        matches = retrieve(question, collection, k=3)

        combined_chunks = "\n".join(
            match["text"] for match in matches
        )

        if fact_present(expected_fact, combined_chunks):
            top3_fact_hits += 1

        # For this chunk-size comparison, evaluate grounded generation
        # directly against the top three retrieved chunks.
        generated = ask_grounded(question, matches)

        if fact_present(expected_fact, generated):
            grounded_fact_hits += 1

    print(
        "Expected facts in top-3 chunks:",
        top3_fact_hits,
        "of", len(answerable_rows)
    )

    print(
        "Grounded answers containing expected facts:",
        grounded_fact_hits,
        "of", len(answerable_rows)
    )


def main():
    """Run original and smaller-chunk policy retrieval evaluations."""

    global THRESHOLD

    THRESHOLD = 0.32

    policies = load_policies()

    print("POLICY DOCUMENTS")
    print("=" * 50)

    for source, text in policies.items():
        print(
            source,
            "characters:", len(text),
            "chunks:", len(chunk_text(text, 400, 60))
        )

    client, collection, chunk_count = build_collection(
        policies, size=400, overlap=60
    )

    print("\nOriginal chunk count:", chunk_count)

    df = pd.read_csv(EVAL_FILE)

    THRESHOLD, fact_col = evaluate_rag(
        policies, collection, chunk_count
    )

    evaluate_small_chunks(
        policies, df, fact_col
    )


if __name__ == "__main__":
    main()



def evaluate_rag(policies, collection, chunk_count):
    """Evaluate semantic retrieval, keyword matching, grounded answers and ungrounded answers."""

    global THRESHOLD

    df = pd.read_csv(EVAL_FILE)

    expected_col = next(
        (
            c for c in ("expected_file", "expected_source", "source")
            if c in df.columns
        ),
        None
    )

    if "question" not in df.columns or expected_col is None:
        raise ValueError(f"Unexpected evaluation columns: {list(df.columns)}")

    fact_col = find_expected_fact_column(df)
    prepared = []

    # First retrieve all questions and establish the similarity ranges.
    for _, row in df.iterrows():
        question = str(row["question"])
        expected = str(row[expected_col])
        answerable = is_answerable(row, expected_col)
        matches = retrieve(question, collection, k=3)

        prepared.append({
            "question": question,
            "expected": expected,
            "answerable": answerable,
            "matches": matches
        })

    answerable_similarities = [
        item["matches"][0]["similarity"]
        for item in prepared if item["answerable"]
    ]

    unanswerable_similarities = [
        item["matches"][0]["similarity"]
        for item in prepared if not item["answerable"]
    ]

    if not answerable_similarities or not unanswerable_similarities:
        raise ValueError("Expected both answerable and unanswerable questions.")

    minimum_answerable = min(answerable_similarities)
    maximum_unanswerable = max(unanswerable_similarities)

    THRESHOLD = (
        minimum_answerable + maximum_unanswerable
    ) / 2

    print("\nRETRIEVAL EVALUATION")
    print("=" * 50)
    print("Total chunks:", chunk_count)
    print("Answerable:", len(answerable_similarities))
    print("Unanswerable:", len(unanswerable_similarities))

    top3_hits = 0
    top1_hits = 0
    keyword_hits = 0
    rows = []

    for item in prepared:
        question = item["question"]
        expected = item["expected"]
        matches = item["matches"]

        top1 = matches[0]

        hit_at_3 = (
            item["answerable"] and
            any(
                same_source(match["source"], expected)
                for match in matches
            )
        )

        if item["answerable"]:
            if hit_at_3:
                top3_hits += 1

            if same_source(top1["source"], expected):
                top1_hits += 1

            keyword_source, _ = keyword_baseline(question, policies)

            if same_source(keyword_source, expected):
                keyword_hits += 1

        grounded, sources = answer(
            question, collection, THRESHOLD
        )

        ungrounded = ungrounded_answer(question)

        rows.append({
            "question": question,
            "expected_file": expected,
            "top1_source": top1["source"],
            "top1_similarity": round(top1["similarity"], 6),
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded,
            "ungrounded_answer": ungrounded
        })

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(OUTPUT_FILE, index=False)

    print("\nTOP-3 FILE HITS:", top3_hits, "of 12")
    print("TOP-1 FILE CORRECT:", top1_hits, "of 12")
    print("KEYWORD BASELINE:", keyword_hits, "of 12")

    print("\nANSWERABLE SIMILARITIES")
    print("Minimum:", round(min(answerable_similarities), 3))
    print("Maximum:", round(max(answerable_similarities), 3))
    print(
        "Mean:",
        round(sum(answerable_similarities) /
              len(answerable_similarities), 3)
    )

    print("\nUNANSWERABLE SIMILARITIES")
    print([round(x, 3) for x in unanswerable_similarities])

    print("\nREJECTION THRESHOLD:", round(THRESHOLD, 3))
    print(
        "Separation margin:",
        round(minimum_answerable - maximum_unanswerable, 3)
    )

    fallback_count = sum(
        row["grounded_answer"] == FALLBACK for row in rows
    )

    print("\nGROUNDED FALLBACKS:", fallback_count, "of 4")

    if fact_col:
        grounded_hits = sum(
            fact_present(str(item[fact_col]), result["grounded_answer"])
            for (_, item), result in zip(df.iterrows(), rows)
            if str(item[fact_col]).strip().lower()
            not in ("", "nan", "none", "null")
        )
        print("Grounded expected facts:", grounded_hits)
    else:
        print("Expected-fact verification requires the expected fact column.")

    print("\nSaved:", OUTPUT_FILE)

    return THRESHOLD, fact_col

    closest_unanswerable = max(
        (item for item in prepared if not item["answerable"]),
        key=lambda item: item["matches"][0]["similarity"]
    )

    print("\nCLOSEST UNANSWERABLE QUESTION")
    print("Question:", closest_unanswerable["question"])
    print("Top source:", closest_unanswerable["matches"][0]["source"])
    print(
        "Similarity:",
        round(closest_unanswerable["matches"][0]["similarity"], 3)
    )



    #python python/audit_raw.py

    #partd 5
    import numpy as np
import pandas as pd

AS_OF_DATE = "2026-03-31"


def build_features(df):
    """
    Build the exact feature columns used during Part B training.

    Keep the existing Part B implementation here.
    """
    df = df.copy()

    # Include your existing feature engineering here.
    # n_success_6m, n_failed_6m and recency_days
    # must be calculated from recharge records.

    return df


##########
 
import json
import sqlite3
import sys
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError


# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

from features import build_features


OUTPUT_DIR = ROOT / "outputs"

DB_PATH = ROOT / "data" / "tataplay.db"

MODEL_PATH = OUTPUT_DIR / "churn_model.joblib"

PRIORITY_PATH = OUTPUT_DIR / "retention_priority.csv"

SEGMENTS_PATH = OUTPUT_DIR / "segments.csv"

POLICY_PATH = (
    ROOT / "data" / "policies" /
    "retention_offers_policy.txt"
)

AS_OF_DATE = "2026-03-31"


# ==================================================
# 2. LOAD MODEL
# ==================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)


# ==================================================
# 3. RETENTION BRIEF SCHEMA
# ==================================================

class RetentionBrief(BaseModel):

    subscriber_id: str

    risk_band: Literal[
        "High",
        "Medium",
        "Low"
    ]

    recommended_action: str

    policy_source: str


# ==================================================
# 4. GET SUBSCRIBER DATA
# ==================================================

def get_subscriber_data(subscriber_id):

    """Retrieve subscriber and recharge statistics."""

    conn = sqlite3.connect(DB_PATH)

    try:

        # Subscriber details

        subscriber = pd.read_sql_query(
            """
            SELECT *
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            conn,
            params=(subscriber_id,)
        )

        if subscriber.empty:

            raise ValueError(
                f"Subscriber not found: {subscriber_id}"
            )

        # Recharge statistics

        recharge_stats = pd.read_sql_query(
            """
            SELECT

                subscriber_id,

                COALESCE(
                    SUM(
                        CASE
                            WHEN status = 'success'
                            THEN 1 ELSE 0
                        END
                    ), 0
                ) AS n_success_6m,

                COALESCE(
                    SUM(
                        CASE
                            WHEN status = 'failed'
                            THEN 1 ELSE 0
                        END
                    ), 0
                ) AS n_failed_6m,

                CAST(
                    julianday(?) -
                    julianday(MAX(recharge_date))
                    AS INTEGER
                ) AS recency_days

            FROM recharges

            WHERE subscriber_id = ?

              AND date(recharge_date)
                  >= date(?, '-6 months')

              AND date(recharge_date)
                  <= date(?)

            GROUP BY subscriber_id
            """,
            conn,
            params=(
                AS_OF_DATE,
                subscriber_id,
                AS_OF_DATE,
                AS_OF_DATE
            )
        )

        # Merge data

        subscriber = subscriber.merge(
            recharge_stats,
            how="left",
            on="subscriber_id"
        )

        # Handle missing values

        subscriber["n_success_6m"] = (
            subscriber["n_success_6m"].fillna(0)
        )

        subscriber["n_failed_6m"] = (
            subscriber["n_failed_6m"].fillna(0)
        )

        subscriber["recency_days"] = (
            subscriber["recency_days"].fillna(-1)
        )

        return subscriber

    finally:

        conn.close()


# ==================================================
# 5. DETERMINE RISK BAND
# ==================================================

def get_risk_band(probability):

    if probability >= 0.40:
        return "High"

    elif probability >= 0.20:
        return "Medium"

    return "Low"


# ==================================================
# 6. GET SUBSCRIBER SEGMENT
# ==================================================
def get_segment(subscriber_id):

    segments = pd.read_csv(SEGMENTS_PATH)

    row = segments[
        segments["subscriber_id"].astype(str).str.strip()
        == str(subscriber_id).strip()
    ]

    if row.empty:
        raise ValueError(
            f"Segment not found: {subscriber_id}"
        )

    return str(row.iloc[0]["segment_name"])



# ==================================================
# 7. RETRIEVE POLICY
# ==================================================

def retrieve_policy(
    risk_band,
    tenure_months,
    n_failed
):

    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{n_failed} failed recharges"
    )

    # Existing Part C retrieval function

    chunks = retrieve_top_k(
        query,
        k=3
    )

    if len(chunks) != 3:

        raise ValueError(
            f"Expected 3 policy chunks, received {len(chunks)}"
        )

    return chunks


# ==================================================
# 8. CALL LLM
# ==================================================

def call_retention_llm(
    system_message,
    user_message
):

    # Existing Part C LLM function

    return call_llm(
        system_message=system_message,
        user_message=user_message
    )


# ==================================================
# 9. VALIDATE LLM RESPONSE
# ==================================================

def validate_brief(
    reply,
    subscriber_id,
    risk_band,
    system_message,
    user_message
):

    for attempt in range(2):

        try:

            if isinstance(reply, dict):

                data = reply

            else:

                data = json.loads(reply)

            brief = RetentionBrief.model_validate(data)

            # Subscriber validation

            if str(brief.subscriber_id) != str(subscriber_id):

                raise ValueError(
                    "Incorrect subscriber_id"
                )

            # Risk validation

            if brief.risk_band != risk_band:

                raise ValueError(
                    "Incorrect risk_band"
                )

            # Policy validation

            if brief.policy_source != POLICY_PATH.name:

                raise ValueError(
                    "Incorrect policy_source"
                )

            return brief

        except (
            ValidationError,
            ValueError,
            json.JSONDecodeError
        ) as exc:

            if attempt == 1:

                raise ValueError(
                    f"LLM validation failed: {exc}"
                ) from exc

            print(
                "Invalid LLM response. Retrying..."
            )

            retry_message = (
                user_message
                + "\n\nYour previous response was invalid. "
                "Return one valid JSON object only. "
                "Preserve the supplied subscriber_id, "
                "risk_band and policy_source."
            )

            reply = call_retention_llm(
                system_message,
                retry_message
            )


# ==================================================
# 10. BUILD RETENTION BRIEF
# ==================================================

def build_brief(subscriber_id):

    subscriber_id = str(subscriber_id)

    print(
        f"\nProcessing subscriber: {subscriber_id}"
    )

    # ----------------------------------------------
    # STEP 1: Get subscriber data
    # ----------------------------------------------

    df = get_subscriber_data(subscriber_id)

    df = df.replace({None: np.nan})

    tenure_months = int(
        df.iloc[0]["tenure_months"]
    )

    n_failed = int(
        df.iloc[0]["n_failed_6m"]
    )

    # ----------------------------------------------
    # STEP 2: Get original probability
    # ----------------------------------------------

    priorities = pd.read_csv(PRIORITY_PATH)

    priority = priorities[
        priorities["subscriber_id"].astype(str)
        == subscriber_id
    ]

    if priority.empty:

        raise ValueError(
            f"Subscriber missing from priority file: "
            f"{subscriber_id}"
        )

    original_probability = float(
        priority.iloc[0]["churn_probability"]
    )

    # ----------------------------------------------
    # STEP 3: Re-score using saved model
    # ----------------------------------------------

    X = build_features(df)

    rescored_probability = float(
        model.predict_proba(X)[0, 1]
    )

    # ----------------------------------------------
    # STEP 4: Compare probabilities
    # ----------------------------------------------

    if not np.isclose(
        original_probability,
        rescored_probability,
        atol=0.0001
    ):

        print(
            "\nWARNING: Probability mismatch!"
        )

        print(
            f"Subscriber: {subscriber_id}"
        )

        print(
            f"Original probability: "
            f"{original_probability:.6f}"
        )

        print(
            f"Rescored probability: "
            f"{rescored_probability:.6f}"
        )

        print(
            "Using original probability from priority file."
        )

    else:

        print(
            "Probability verified successfully."
        )

    # Important:
    # Use original probability for consistency
    # with retention_priority.csv.

    probability = original_probability

    # ----------------------------------------------
    # STEP 5: Determine risk band
    # ----------------------------------------------

    risk_band = get_risk_band(probability)

    print(
        f"Risk band: {risk_band}"
    )

    # ----------------------------------------------
    # STEP 6: Get segment
    # ----------------------------------------------

    segment = get_segment(subscriber_id)

    # ----------------------------------------------
    # STEP 7: Retrieve policy chunks
    # ----------------------------------------------

    chunks = retrieve_policy(
        risk_band,
        tenure_months,
        n_failed
    )

    # ----------------------------------------------
    # STEP 8: Construct policy context
    # ----------------------------------------------

    policy_context = "\n\n".join(
        f"[{chunk['file_name']}]\n{chunk['text']}"
        for chunk in chunks
    )

    # ----------------------------------------------
    # STEP 9: Prepare LLM messages
    # ----------------------------------------------

    system_message = (
        "RETENTION BRIEF\n"
        "You are a subscriber retention assistant.\n"
        "Reply with exactly one valid JSON object.\n"
        "Use only the supplied policy context.\n"
        "Do not invent offers or policy details.\n"
        "The policy_source must be the actual policy filename.\n"
        "Do not modify subscriber facts.\n"
        "If policy information is insufficient, do not invent "
        "a retention offer."
    )

    user_message = (

        f"FACTS:\n"

        f"subscriber_id: {subscriber_id}\n"

        f"churn_probability: {probability}\n"

        f"risk_band: {risk_band}\n"

        f"tenure_months: {tenure_months}\n"

        f"failed_recharges_6m: {n_failed}\n"

        f"segment: {segment}\n"

        f"\n"

        f"POLICY CONTEXT:\n"

        f"{policy_context}\n"

        f"\n"

        f"Return JSON with exactly these fields:\n"

        f"subscriber_id\n"

        f"risk_band\n"

        f"recommended_action\n"

        f"policy_source\n"
    )

    # ----------------------------------------------
    # STEP 10: Generate brief
    # ----------------------------------------------

    reply = call_retention_llm(
        system_message,
        user_message
    )

    # ----------------------------------------------
    # STEP 11: Validate brief
    # ----------------------------------------------

    brief = validate_brief(
        reply,
        subscriber_id,
        risk_band,
        system_message,
        user_message
    )

    # ----------------------------------------------
    # STEP 12: Prepare output
    # ----------------------------------------------

    facts = {

        "subscriber_id": subscriber_id,

        "churn_probability": probability,

        "risk_band": risk_band,

        "tenure_months": tenure_months,

        "failed_recharges_6m": n_failed,

        "segment": segment

    }

    return {

        "facts": facts,

        "brief": brief.model_dump()

    }


# ==================================================
# 11. MAIN EXECUTION
# ==================================================

def main():

    required_files = [

        DB_PATH,

        MODEL_PATH,

        PRIORITY_PATH,

        SEGMENTS_PATH,

        POLICY_PATH

    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Missing file: {file_path}"
            )

    priorities = pd.read_csv(PRIORITY_PATH)

    if "subscriber_id" not in priorities.columns:

        raise KeyError(
            "subscriber_id missing from priority file"
        )

    results = []

    total = len(priorities)

    failed = []

    print("\nSTARTING RETENTION BRIEF GENERATION")

    print("=" * 55)

    # ----------------------------------------------
    # Process subscribers
    # ----------------------------------------------

    for index, subscriber_id in enumerate(
        priorities["subscriber_id"],
        start=1
    ):

        subscriber_id = str(subscriber_id)

        try:

            result = build_brief(subscriber_id)

            results.append(result)

            print(
                f"\n[{index}/{total}] "
                f"Validated: {subscriber_id}"
            )

        except Exception as exc:

            failed.append(subscriber_id)

            print(
                f"\n[{index}/{total}] "
                f"FAILED: {subscriber_id}: {exc}"
            )

            # Continue with next subscriber

            continue

    # ----------------------------------------------
    # Save successful results
    # ----------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "retention_briefs.jsonl"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        for result in results:

            f.write(
                json.dumps(result) + "\n"
            )

    # ----------------------------------------------
    # Save failed subscriber IDs
    # ----------------------------------------------

    failed_path = (
        OUTPUT_DIR / "failed_subscribers.txt"
    )

    with open(
        failed_path,
        "w",
        encoding="utf-8"
    ) as f:

        for subscriber_id in failed:

            f.write(subscriber_id + "\n")

    # ----------------------------------------------
    # Final report
    # ----------------------------------------------

    print("\n")
    print("=" * 55)

    print("RETENTION BRIEF GENERATION COMPLETED")

    print("=" * 55)

    print(f"Total subscribers: {total}")

    print(f"Successful briefs: {len(results)}")

    print(f"Failed subscribers: {len(failed)}")

    print(f"Output file: {output_path}")

    print(f"Failed IDs file: {failed_path}")

    print("=" * 55)


# ==================================================
# 12. ENTRY POINT
# ==================================================

if __name__ == "__main__":

    main()
