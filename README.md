# Fraud Detection & Risk Scoring System

An end-to-end fraud detection pipeline built on 10,000+ synthetic financial transactions, simulating a real-world banking risk monitoring system. The project is structured to reflect production-oriented data science and analytics patterns such as behavioral feature engineering, probability-based risk scoring, statistical hypothesis testing, and executive-level Power BI reporting.

## Tech Stack

### Data Engineering
- Python
- Pandas
- NumPy
- SQLite

### Machine Learning
- Scikit-learn
- Logistic Regression
- Random Forest Classifier
- StandardScaler

### Statistical Analysis
- SciPy
- Bootstrap Confidence Intervals
- Independent Samples T-test

### Visualization & Reporting
- Matplotlib
- Seaborn
- Power BI Desktop

## Features

- Synthetic dataset generation of 10,500 financial transactions with realistic ~3% fraud rate
- SQL schema design and fraud rate analysis by merchant category using SQLite
- Spend Velocity feature using rolling 24-hour average transaction amount per customer
- Merchant Pattern Score measuring per-customer merchant category visit frequency
- Anomaly Score using Z-score detection with binary flag at 3 standard deviations
- Stratified 80/20 train-test split to handle class imbalance correctly
- Precision-Recall analysis instead of accuracy for imbalanced fraud classification
- 95% confidence intervals for F1, Precision, and Recall via bootstrap resampling (1,000 iterations)
- Probability-based Risk Score (0–100) derived from model `predict_proba` outputs
- Risk categorization into Low (0–30), Medium (31–70), and High (71–100) Risk tiers
- Hypothesis testing to validate statistical difference in Spend Velocity between risk groups
- 3-page interactive Power BI dashboard simulating banking monitoring and executive reporting workflows

## Project Structure

```text
.
|-- step1_data_foundation.py
|-- step2_feature_engineering.py
|-- step3_modeling.py
|-- step4a_risk_scoring.py
|-- transactions.csv
|-- transactions_engineered.csv
|-- fraud_risk_scores_powerbi.csv
|-- fraud_detection.db
|-- correlation_heatmap.png
|-- pr_curve_comparison.png
|-- risk_distribution.png
|-- logistic_model.pkl
|-- random_forest_model.pkl
|-- scaler.pkl
`-- FraudDetection_Dashboard.pbix
```

## Architecture Overview

### Pipeline Flow

1. Raw transaction data is synthesized with realistic fraud patterns and stored in SQLite.
2. Behavioral features are engineered per customer using rolling statistics and Z-scores.
3. Features are scaled and fed into Logistic Regression and Random Forest classifiers.
4. Model outputs are converted into a continuous 0–100 Risk Score per transaction.
5. Statistical tests validate the scoring system's discriminative power.
6. Final scored dataset is exported to Power BI for dashboard reporting.

### Feature Engineering Flow

- `Spend_Velocity` — rolling 24-hour mean Amount per Customer_ID; filled with customer global mean where history is insufficient
- `Merchant_Pattern_Score` — proportion of transactions per customer per merchant category, value between 0.0 and 1.0
- `Anomaly_Score` — Z-score of Amount relative to the customer's historical mean spend
- `Is_Anomaly` — binary flag set to 1 where abs(Anomaly_Score) > 3

### Scoring Flow

- Random Forest `predict_proba` produces fraud probability per transaction
- `Risk_Score = round(fraud_probability * 100, 2)`
- `0–30` → Low Risk | `31–70` → Medium Risk | `71–100` → High Risk
- Independent samples T-test confirms Spend Velocity difference between High and Low Risk groups at alpha = 0.05

## Dataset Schema

```text
Transaction_ID      : string   (TXN_000001 format)
Timestamp           : datetime (spanning last 90 days)
Customer_ID         : string   (CUST_001 format, 500 unique customers)
Amount              : float    (1.00 – 15000.00)
Merchant_Category   : string   (Groceries, Electronics, Travel, Dining,
                                Healthcare, Entertainment, Fuel)
Location            : string   (Mumbai, Delhi, Bangalore, Hyderabad, Chennai,
                                Kolkata, Pune, Ahmedabad, Jaipur, Lucknow)
Is_Fraud            : int      (0 or 1, ~3% fraud rate)
```

## Running the Pipeline

### 1. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy openpyxl
```

### 2. Run scripts in order

```bash
python step1_data_foundation.py
```

```bash
python step2_feature_engineering.py
```

```bash
python step3_modeling.py
```

```bash
python step4a_risk_scoring.py
```

### 3. Open the dashboard

Open `FraudDetection_Dashboard.pbix` in Power BI Desktop (Windows). Refresh the data source to point to the local `fraud_risk_scores_powerbi.csv` file.

## Power BI Dashboard

### Page 1 — Executive Summary

- KPI Cards: Total Transactions, Total Fraud Cases, Fraud Rate %, Avg Risk Score
- Fraud Rate % by Merchant Category (Bar Chart)
- Total Transactions by Location (Bar Chart)
- Risk Category Breakdown (Donut Chart)

### Page 2 — Transaction Risk Analysis

- Risk Score Distribution (Column Chart)
- Amount vs Risk Score colored by Is_Fraud label (Scatter Plot)
- High Risk Transactions by Merchant Category (Stacked Bar Chart)
- Transaction Volume Trend (Line Chart)
- Anomaly Flagged Transactions filtered to `Is_Anomaly = 1` (Table)

### Page 3 — Customer Deep Dive

- Customer_ID filter (List Slicer)
- Risk_Category filter (List Slicer)
- Spend Velocity over Time (Line Chart)
- Merchant Pattern Score by Category (Bar Chart)
- Full Transaction History sorted by Risk Score descending (Table)

## DAX Measures

```dax
Total Transactions = COUNTROWS('fraud_risk_scores_powerbi')

Total Fraud Cases = SUM('fraud_risk_scores_powerbi'[Is_Fraud])

Fraud Rate % =
  DIVIDE(
    SUM('fraud_risk_scores_powerbi'[Is_Fraud]),
    COUNTROWS('fraud_risk_scores_powerbi')
  ) * 100

Avg Risk Score = AVERAGE('fraud_risk_scores_powerbi'[Risk_Score])

High Risk Count =
  CALCULATE(
    COUNTROWS('fraud_risk_scores_powerbi'),
    'fraud_risk_scores_powerbi'[Risk_Category] = "High Risk"
  )

Avg Spend Velocity = AVERAGE('fraud_risk_scores_powerbi'[Spend_Velocity])
```

## SQL Queries

### Fraud Rate by Merchant Category

```sql
SELECT
    Merchant_Category,
    COUNT(*) AS Total_Transactions,
    SUM(Is_Fraud) AS Total_Fraud,
    ROUND(100.0 * SUM(Is_Fraud) / COUNT(*), 2) AS Fraud_Rate_Pct
FROM transactions
GROUP BY Merchant_Category
ORDER BY Fraud_Rate_Pct DESC;
```

## Testing

Run the pipeline end to end:

```bash
python step1_data_foundation.py
python step2_feature_engineering.py
python step3_modeling.py
python step4a_risk_scoring.py
```

Verify outputs:

```bash
# Confirm transactions.csv has 10,500 rows
# Confirm fraud rate is approximately 3%
# Confirm fraud_risk_scores_powerbi.csv has 13 columns
# Confirm Risk_Score values are between 0 and 100
# Confirm Risk_Category values are only Low Risk, Medium Risk, or High Risk
```

## Key Results

- ~3% fraud rate maintained across 10,500 synthetic transactions
- Random Forest outperformed Logistic Regression on Precision-Recall analysis
- Hypothesis test confirmed statistically significant difference in Spend Velocity between High Risk and Low Risk groups (p < 0.05)
- Risk scoring system reduced false positives through probability calibration and behavioral feature tuning

## Notes

- All features are engineered without data leakage — StandardScaler is fit on training data only and applied to test data separately.
- `scaler.pkl` is saved alongside model files to ensure consistent feature transformation during scoring.
- Power BI dashboard is built on a single flat CSV export — no live database connection is required.
- The dataset uses Indian metro cities and INR-range transaction amounts to reflect a realistic South Asian banking context.
- Precision-Recall analysis is used instead of accuracy because accuracy is misleading on imbalanced datasets where 97% non-fraud gives a deceptively high score.

## Future Enhancements

- Real-time transaction scoring via FastAPI endpoint
- SHAP values for model explainability and feature attribution
- XGBoost and LightGBM model comparison
- Automated retraining pipeline with GitHub Actions
- Streamlit dashboard as an open-source alternative to Power BI
- Role-based analyst and executive dashboard views

## Author

Amit
