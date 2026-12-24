# Customer Churn Analysis and Prediction Using Logistic Regression

## 1. Project Overview

Customer churn is a major challenge for telecom companies. This project analyzes customer behavior and builds a Machine Learning model to predict whether a customer is likely to leave the service.

Using **Logistic Regression**, the project identifies high-risk customers, explores factors associated with churn, and provides data-driven recommendations to improve customer retention.

## 2. Project Objectives

- Analyze customer demographics, services, contracts, and payment methods.
- Identify patterns associated with customer churn.
- Perform data cleaning, preprocessing, and feature engineering.
- Build and optimize a Logistic Regression model.
- Evaluate model performance using classification metrics.
- Identify high-risk customers and suggest retention strategies.

## 3. Dataset

The project uses four CSV files:

| File | Description |
|---|---|
| `churn_data.csv` | Customer churn information |
| `customer_data.csv` | Customer demographic and account details |
| `internet_data.csv` | Internet service-related information |
| `Telecom_Churn_Data_Dictionary.csv` | Definitions and descriptions of dataset variables |

The three customer datasets are merged using `customerID`, producing a combined dataset of **7,043 customer records**.

## 4. Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Statsmodels
- Joblib
- Jupyter Notebook / Google Colab

## 5. Project Workflow

1. Data loading and merging
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature engineering
5. Train-test splitting
6. Logistic Regression model training
7. Hyperparameter tuning using GridSearchCV
8. Model evaluation and threshold optimization
9. Customer risk segmentation
10. Business insights and retention recommendations

## 6. Model Performance

The final Logistic Regression model achieved the following results on the test dataset:

| Metric | Score |
|---|---:|
| ROC-AUC | 0.8459 |
| PR-AUC | 0.6555 |
| Brier Score | 0.1358 |

The optimized classification threshold of **0.36** achieved an F1-score of **0.6289** during out-of-fold threshold evaluation.

## 7. Key Business Insights

- Month-to-month contract customers have a higher churn rate than long-term contract customers.
- Fiber optic customers show comparatively high churn.
- Electronic check users have a higher churn rate.
- Customers with shorter tenure are more likely to leave.
- Fiber optic customers without technical support show particularly high churn.

## 8. Customer Risk Segmentation

Customers are divided into four risk categories based on predicted churn probability:

| Risk Category | Number of Customers |
|---|---:|
| Low | 724 |
| Medium | 265 |
| High | 221 |
| Critical | 199 |

The High and Critical categories contain **420 customers**, with an estimated monthly revenue exposure of **$19,827.81**.

## 9. Business Recommendations

- Prioritize retention efforts for high-risk and critical-risk customers.
- Provide technical support and security service offers to fiber optic customers.
- Introduce onboarding programs for new customers.
- Encourage customers to choose long-term contracts.
- Promote automatic payment methods.

## 10. Project Structure

```text
Customer-Churn-Analysis/
│
├── churn_data.csv
├── customer_data.csv
├── internet_data.csv
├── Telecom_Churn_Data_Dictionary.csv
│
├── telecom_churn_prediction.ipynb
├── logistic_regression_churn_pipeline.joblib
├── high_risk_customers.csv
│
└── README.md
```

## 11. How to Run the Project

**Step 1: Clone the repository**

```bash
git clone <repository-url>
```

**Step 2: Install the required libraries**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels joblib jupyter
```

**Step 3: Open Jupyter Notebook**

```bash
jupyter notebook
```

**Step 4:** Open `telecom_churn_prediction.ipynb` and run the cells.

Make sure all four CSV files are available in the appropriate project directory.

## 12. Conclusion

This project demonstrates how Logistic Regression can be used to analyze customer churn and identify subscribers who may be at risk of leaving a telecom service.

The model provides useful insights into customer behavior and helps businesses prioritize retention efforts using data-driven predictions.

---

**Project Type:** Supervised Machine Learning – Binary Classification  
**Algorithm:** Logistic Regression
