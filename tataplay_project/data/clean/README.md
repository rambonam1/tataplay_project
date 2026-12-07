# Data Cleaning & Query Documentation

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


---

# Part B: Feature Engineering, Splitting & Target Leakage

## 1. Train / Validation / Test Splits Purpose
- **Train Set (1,440 rows, 308 churners)**: Used to fit the parameter weights of the machine learning algorithms.
- **Validation Set (480 rows, 103 churners)**: Used to tune model hyperparameters and evaluate experimental variations during model development.
- **Test Set (480 rows, 103 churners)**: Used purely at the very end of model development to report unbiased generalization capability, and must never be used to make parameter or hyperparameter decisions.

## 2. Target Leakage Verification
- **Leaky Columns**: `closure_request_logged` (indicates customer request for connection termination) and `next_cycle_recharge_inr` (absent/NaN for churned accounts).
- **Leakage Performance Comparison**:
  - **With Leakage (Leaky Model)**: Validation Accuracy = 0.983, Churn-Class F1 = 0.961.
  - **Without Leakage (Clean Model)**: Validation Accuracy = 0.829, Churn-Class F1 = 0.523.

- **Why Leaky Score is Unusable in Production**:
  The high leaky model performance is an illusion because `closure_request_logged` and `next_cycle_recharge_inr` are generated concurrently with or after the churn event occurs. In a real-world predictive scenario where predictions are made prior to April 2026, these future-looking signals do not exist, leading to a catastrophic model failure in production.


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
