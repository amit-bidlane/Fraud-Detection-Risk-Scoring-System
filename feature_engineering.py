import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


transactions_df = pd.read_csv("transactions.csv", parse_dates=["Timestamp"])
transactions_df = transactions_df.sort_values(
    ["Customer_ID", "Timestamp"],
    ascending=[True, True],
).reset_index(drop=True)

customer_mean_amount = transactions_df.groupby("Customer_ID")["Amount"].transform("mean")
customer_std_amount = transactions_df.groupby("Customer_ID")["Amount"].transform("std")
customer_transaction_count = transactions_df.groupby("Customer_ID")["Transaction_ID"].transform(
    "count"
)


def calculate_spend_velocity(customer_transactions):
    rolling_amount = (
        customer_transactions.set_index("Timestamp")["Amount"]
        .rolling("24h", closed="left")
        .mean()
    )
    rolling_amount.index = customer_transactions.index
    return rolling_amount


transactions_df["Spend_Velocity"] = transactions_df.groupby(
    "Customer_ID",
    group_keys=False,
).apply(calculate_spend_velocity)
transactions_df["Spend_Velocity"] = transactions_df["Spend_Velocity"].fillna(
    customer_mean_amount
)

customer_category_count = transactions_df.groupby(
    ["Customer_ID", "Merchant_Category"]
)["Transaction_ID"].transform("count")
transactions_df["Merchant_Pattern_Score"] = (
    customer_category_count / customer_transaction_count
)

safe_customer_std_amount = customer_std_amount.replace(0, np.nan)
transactions_df["Anomaly_Score"] = (
    (transactions_df["Amount"] - customer_mean_amount) / safe_customer_std_amount
)
transactions_df["Anomaly_Score"] = transactions_df["Anomaly_Score"].where(
    customer_transaction_count > 1,
    0.0,
)
transactions_df["Anomaly_Score"] = transactions_df["Anomaly_Score"].fillna(0.0)
transactions_df["Is_Anomaly"] = (
    transactions_df["Anomaly_Score"].abs() > 3
).astype(int)

transactions_df.to_csv("transactions_engineered.csv", index=False)

correlation_columns = [
    "Amount",
    "Spend_Velocity",
    "Merchant_Pattern_Score",
    "Anomaly_Score",
    "Is_Anomaly",
    "Is_Fraud",
]

correlation_matrix = transactions_df[correlation_columns].corr()

plt.figure(figsize=(10, 7))
sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    linewidths=0.5,
)
plt.title("Feature Correlation Heatmap — Fraud Detection")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=300)
plt.close()
