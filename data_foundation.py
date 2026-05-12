import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime, timedelta
import random


np.random.seed(42)
random.seed(42)

TOTAL_TRANSACTIONS = 10500
TOTAL_CUSTOMERS = 500
FRAUD_RATE = 0.03

merchant_categories = [
    "Groceries",
    "Electronics",
    "Travel",
    "Dining",
    "Healthcare",
    "Entertainment",
    "Fuel",
]

locations = [
    "Mumbai",
    "Delhi",
    "Bangalore",
    "Hyderabad",
    "Chennai",
    "Kolkata",
    "Pune",
    "Ahmedabad",
    "Jaipur",
    "Lucknow",
]

transaction_ids = [f"TXN_{i:06d}" for i in range(1, TOTAL_TRANSACTIONS + 1)]
customer_ids = [f"CUST_{i:03d}" for i in range(1, TOTAL_CUSTOMERS + 1)]

current_time = datetime.now()
start_time = current_time - timedelta(days=90)
random_seconds = np.random.randint(
    0,
    int((current_time - start_time).total_seconds()) + 1,
    TOTAL_TRANSACTIONS,
)
timestamps = [start_time + timedelta(seconds=int(seconds)) for seconds in random_seconds]

amounts = np.round(np.random.uniform(1.00, 15000.00, TOTAL_TRANSACTIONS), 2)

is_fraud = np.zeros(TOTAL_TRANSACTIONS, dtype=int)
fraud_count = int(TOTAL_TRANSACTIONS * FRAUD_RATE)
fraud_indices = np.random.choice(TOTAL_TRANSACTIONS, fraud_count, replace=False)
is_fraud[fraud_indices] = 1

transactions_df = pd.DataFrame(
    {
        "Transaction_ID": transaction_ids,
        "Timestamp": timestamps,
        "Customer_ID": np.random.choice(customer_ids, TOTAL_TRANSACTIONS),
        "Amount": amounts,
        "Merchant_Category": np.random.choice(merchant_categories, TOTAL_TRANSACTIONS),
        "Location": np.random.choice(locations, TOTAL_TRANSACTIONS),
        "Is_Fraud": is_fraud,
    }
)

transactions_df.to_csv("transactions.csv", index=False)

connection = sqlite3.connect("fraud_detection.db")
cursor = connection.cursor()

cursor.execute("DROP TABLE IF EXISTS transactions")
cursor.execute(
    """
    CREATE TABLE transactions (
        Transaction_ID TEXT,
        Timestamp TIMESTAMP,
        Customer_ID TEXT,
        Amount REAL,
        Merchant_Category TEXT,
        Location TEXT,
        Is_Fraud INTEGER
    )
    """
)

transactions_df.to_sql("transactions", connection, if_exists="append", index=False)

fraud_by_category_query = """
SELECT
    Merchant_Category,
    ROUND(100.0 * SUM(Is_Fraud) / COUNT(*), 2) AS Fraud_Rate_Percent,
    COUNT(*) AS Total_Transaction_Count,
    SUM(Is_Fraud) AS Total_Fraud_Count
FROM transactions
GROUP BY Merchant_Category
ORDER BY Merchant_Category
"""

fraud_by_category_df = pd.read_sql_query(fraud_by_category_query, connection)

print("\nFraud Rate by Merchant Category")
print("-" * 82)
print(
    f"{'Merchant_Category':<22}"
    f"{'Fraud Rate (%)':>18}"
    f"{'Transaction Count':>22}"
    f"{'Fraud Count':>20}"
)
print("-" * 82)
for row in fraud_by_category_df.itertuples(index=False):
    print(
        f"{row.Merchant_Category:<22}"
        f"{row.Fraud_Rate_Percent:>18.2f}"
        f"{row.Total_Transaction_Count:>22}"
        f"{row.Total_Fraud_Count:>20}"
    )
print("-" * 82)

total_transactions = len(transactions_df)
total_fraud_cases = int(transactions_df["Is_Fraud"].sum())
overall_fraud_rate = (total_fraud_cases / total_transactions) * 100
amount_min = transactions_df["Amount"].min()
amount_max = transactions_df["Amount"].max()
amount_mean = transactions_df["Amount"].mean()

print("\nData Distribution Summary")
print("-" * 82)
print(f"Total transactions: {total_transactions}")
print(f"Total fraud cases: {total_fraud_cases}")
print(f"Overall fraud rate: {overall_fraud_rate:.2f}%")
print(f"Amount range: min={amount_min:.2f}, max={amount_max:.2f}, mean={amount_mean:.2f}")

print("\nTransaction Count per Merchant_Category")
print("-" * 82)
merchant_counts = transactions_df["Merchant_Category"].value_counts().reindex(merchant_categories)
for merchant_category, count in merchant_counts.items():
    print(f"{merchant_category:<22}{count:>10}")

print("\nTransaction Count per Location")
print("-" * 82)
location_counts = transactions_df["Location"].value_counts().reindex(locations)
for location, count in location_counts.items():
    print(f"{location:<22}{count:>10}")

connection.commit()
connection.close()
