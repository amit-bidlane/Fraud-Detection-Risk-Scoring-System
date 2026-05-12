import pandas as pd
import numpy as np
import pickle
import scipy
import matplotlib.pyplot as plt
import seaborn as sns


transactions_df = pd.read_csv("transactions_engineered.csv")

with open("random_forest_model.pkl", "rb") as model_file:
    random_forest_model = pickle.load(model_file)

with open("scaler.pkl", "rb") as scaler_file:
    scaler = pickle.load(scaler_file)

feature_columns = [
    "Amount",
    "Spend_Velocity",
    "Merchant_Pattern_Score",
    "Anomaly_Score",
    "Is_Anomaly",
]

X = transactions_df[feature_columns]
X_scaled = scaler.transform(X)

fraud_probabilities = random_forest_model.predict_proba(X_scaled)[:, 1]
transactions_df["Risk_Score"] = np.round(fraud_probabilities * 100, 2)

risk_conditions = [
    transactions_df["Risk_Score"] <= 30,
    (transactions_df["Risk_Score"] >= 31) & (transactions_df["Risk_Score"] <= 70),
    transactions_df["Risk_Score"] >= 71,
]
risk_categories = ["Low Risk", "Medium Risk", "High Risk"]
transactions_df["Risk_Category"] = np.select(
    risk_conditions,
    risk_categories,
    default="Medium Risk",
)

high_risk_spend_velocity = transactions_df.loc[
    transactions_df["Risk_Category"] == "High Risk",
    "Spend_Velocity",
]
low_risk_spend_velocity = transactions_df.loc[
    transactions_df["Risk_Category"] == "Low Risk",
    "Spend_Velocity",
]

t_statistic, p_value = scipy.stats.ttest_ind(
    high_risk_spend_velocity,
    low_risk_spend_velocity,
    equal_var=False,
)

high_risk_mean = high_risk_spend_velocity.mean()
low_risk_mean = low_risk_spend_velocity.mean()
alpha = 0.05

print("\nSpend Velocity T-Test: High Risk vs Low Risk")
print("-" * 62)
print(f"Mean Spend_Velocity for High Risk group: {high_risk_mean:.4f}")
print(f"Mean Spend_Velocity for Low Risk group: {low_risk_mean:.4f}")
print(f"T-statistic: {t_statistic:.4f}")
print(f"P-value: {p_value:.6f}")

if p_value < alpha:
    print(
        "Conclusion: The difference in Spend_Velocity between High Risk and "
        "Low Risk transactions is statistically significant at alpha = 0.05."
    )
else:
    print(
        "Conclusion: The difference in Spend_Velocity between High Risk and "
        "Low Risk transactions is not statistically significant at alpha = 0.05."
    )

risk_category_order = ["Low Risk", "Medium Risk", "High Risk"]
risk_counts = transactions_df["Risk_Category"].value_counts().reindex(
    risk_category_order,
    fill_value=0,
)

sns.set_style("whitegrid")
plt.figure(figsize=(8, 5))
sns.barplot(
    x=risk_counts.index,
    y=risk_counts.values,
    hue=risk_counts.index,
    palette={
        "Low Risk": "green",
        "Medium Risk": "orange",
        "High Risk": "red",
    },
    order=risk_category_order,
    legend=False,
)
plt.xlabel("Risk Category")
plt.ylabel("Transaction Count")
plt.title("Transaction Count by Risk Category")
plt.tight_layout()
plt.savefig("risk_distribution.png", dpi=300)
plt.close()

powerbi_columns = [
    "Transaction_ID",
    "Timestamp",
    "Customer_ID",
    "Amount",
    "Merchant_Category",
    "Location",
    "Is_Fraud",
    "Spend_Velocity",
    "Merchant_Pattern_Score",
    "Anomaly_Score",
    "Is_Anomaly",
    "Risk_Score",
    "Risk_Category",
]

transactions_df[powerbi_columns].to_csv("fraud_risk_scores_powerbi.csv", index=False)
