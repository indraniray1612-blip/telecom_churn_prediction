# Customer Churn Analysis and Prediction Using Logistic Regression

## 1. Project Overview

This project analyzes telecom customer data and builds a **Logistic Regression model** to predict whether a customer is likely to leave the company (Churn = Yes) or remain (Churn = No).

It follows an end-to-end machine learning workflow, including data integration, Exploratory Data Analysis (EDA), feature engineering, model training, hyperparameter tuning, evaluation, and business interpretation.

The project also focuses on identifying high-risk customers and estimating potential revenue exposure to support customer-retention strategies.

## 2. Objectives

- Analyze customer churn patterns across different customer segments.
- Combine multiple customer datasets.
- Handle missing values and perform data preprocessing.
- Engineer domain-specific features.
- Train and optimize a Logistic Regression model.
- Evaluate performance using classification metrics and ROC/PR curves.
- Interpret important features using Odds Ratios and confidence intervals.
- Identify high-risk customers and potential revenue loss.

## 3. Dataset

The project uses three CSV files containing telecom customer information.

| File | Description |
|---|---|
| `churn_data.csv` | Account, billing, contract, and churn information |
| `customer_data.csv` | Customer demographic information |
| `internet_data.csv` | Phone, internet, and additional services |

An additional data dictionary, `Telecom_Churn_Data_Dictionary.csv`, provides descriptions of the dataset variables.

The three datasets are merged using `customerID`, resulting in **7,043 unique customer records**.

**Target Variable:** `Churn`
- `Yes` – Customer discontinued the service.
- `No` – Customer remained with the company.

Missing `TotalCharges` values belonging to new customers with zero tenure are replaced with `0.0`, preserving all customer records.

## 4. Technologies and Libraries

- Python
- Jupyter Notebook / Google Colab
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Statsmodels
- Joblib

## 5. Project Structure

```text
Project/
│
├── telecom_churn_prediction.ipynb
├── README.md
├── churn_data.csv
├── customer_data.csv
├── internet_data.csv
├── Telecom_Churn_Data_Dictionary.csv
├── logistic_regression_churn_pipeline.joblib
└── high_risk_customers.csv
```

## 6. Project Workflow

1. **Data Loading and Integration:** Load and merge the three datasets using `customerID`.
2. **Exploratory Data Analysis:** Analyze churn distribution, customer demographics, contracts, billing, and services.
3. **Data Preprocessing:** Handle missing values, encode categorical features, and scale numerical features.
4. **Feature Engineering:** Create seven domain-specific features to capture customer behavior and service-related patterns.
5. **Model Building:** Train Logistic Regression using L1, L2, and ElasticNet regularization.
6. **Hyperparameter Tuning:** Apply GridSearchCV with 5-fold stratified cross-validation.
7. **Threshold Optimization:** Use out-of-fold predictions to compare classification thresholds.
8. **Model Evaluation:** Evaluate ROC-AUC, PR-AUC, precision, recall, F1-score, and Brier score.
9. **Feature Interpretation:** Analyze Odds Ratios, 95% bootstrap confidence intervals, and VIF.
10. **Business Analysis:** Perform decile lift analysis and classify customers into revenue-risk tiers.

## 7. Model Performance

The best-performing model uses L1-regularized Logistic Regression.

**Best Model Configuration:**

```python
LogisticRegression(
    penalty='l1',
    C=0.25,
    solver='liblinear',
    class_weight=None
)
```

### Held-Out Test Results

| Metric | Score |
|---|---:|
| ROC-AUC | 0.8459 |
| PR-AUC | 0.6555 |
| Brier Score | 0.1358 |

### Threshold Comparison

| Threshold | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| 0.50 | 80.27% | 66.44% | 51.87% | 0.5826 |
| 0.36 | 78.14% | 57.24% | 69.79% | 0.6289 |
| 0.24 | 73.10% | 49.59% | 81.28% | 0.6160 |

The 0.36 threshold provides a better balance between precision and recall for identifying potential churners.

## 8. Key Business Insights

- Overall customer churn rate: **26.54%**.
- Month-to-month contract customers show a churn rate of **42.7%**.
- Fiber optic customers show a churn rate of **41.9%**.
- Electronic check users show a churn rate of **45.3%**.
- Customers with 0–6 months of tenure show a churn rate of **52.9%**.
- Fiber optic customers without security or support services show a churn rate of **49.4%**.

### Customer Risk Segmentation

| Risk Tier | Subscribers | Actual Churn Rate |
|---|---:|---:|
| Low | 724 | 7.0% |
| Medium | 265 | 30.2% |
| High | 221 | 45.7% |
| Critical | 199 | 71.4% |

The High and Critical risk groups contain 420 customers, with approximately **$19,827.81 in expected monthly revenue at risk** in the test dataset.

## 9. Business Recommendations

- Prioritize retention campaigns for High and Critical risk customers.
- Introduce onboarding support and regular check-ins for new subscribers.
- Encourage longer-term contracts through loyalty benefits and discounts.
- Promote security and technical support service bundles.
- Encourage customers to switch to automatic payment methods.

## 10. How to Run

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels joblib jupyter
```

1. Download or clone the repository.
2. Place all three dataset CSV files in the project directory.
3. Open `telecom_churn_prediction.ipynb` using Jupyter Notebook or Google Colab.
4. Run all cells sequentially.

The notebook also includes a Google Colab upload helper.

## 11. Conclusion

This project demonstrates how Logistic Regression can be used to analyze telecom customer behavior and predict potential churn.

Through feature engineering, cross-validation, regularization tuning, threshold optimization, and statistical interpretation, the project achieves a test ROC-AUC of **0.8459**.

The resulting predictions and customer risk segmentation provide actionable insights that can help telecom businesses prioritize retention efforts and investigate potential revenue losses.

## 12. Project Details

| Detail | Description |
|---|---|
| Domain | Data Science / Machine Learning |
| Language | Python |
| Algorithm | Logistic Regression |
| Regularization | L1, L2, ElasticNet |
| Validation | 5-Fold Stratified Cross-Validation |
| Hyperparameter Tuning | GridSearchCV |
| Model Saving | Joblib |
