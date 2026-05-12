import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    precision_recall_curve,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)


transactions_df = pd.read_csv("transactions_engineered.csv")

feature_columns = [
    "Amount",
    "Spend_Velocity",
    "Merchant_Pattern_Score",
    "Anomaly_Score",
    "Is_Anomaly",
]
target_column = "Is_Fraud"

X = transactions_df[feature_columns]
y = transactions_df[target_column]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42,
)

print("\nClass Distribution")
print("-" * 48)
print("Train Set")
print(y_train.value_counts().sort_index().to_string())
print("\nTest Set")
print(y_test.value_counts().sort_index().to_string())

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight="balanced",
)
logistic_model.fit(X_train_scaled, y_train)
logistic_predictions = logistic_model.predict(X_test_scaled)
logistic_probabilities = logistic_model.predict_proba(X_test_scaled)[:, 1]

random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
)
random_forest_model.fit(X_train_scaled, y_train)
random_forest_predictions = random_forest_model.predict(X_test_scaled)
random_forest_probabilities = random_forest_model.predict_proba(X_test_scaled)[:, 1]

"""
Precision-recall matters more than accuracy for imbalanced fraud datasets because
accuracy can look high when the model mostly predicts the majority non-fraud
class. Fraud detection needs sharper visibility into how many predicted frauds
are correct and how many true fraud cases are being caught, so precision, recall,
F1 score, and average precision are more informative than accuracy alone.
"""

print("\nLogistic Regression Classification Report")
print("-" * 48)
print(classification_report(y_test, logistic_predictions, zero_division=0))

print("\nRandom Forest Classification Report")
print("-" * 48)
print(classification_report(y_test, random_forest_predictions, zero_division=0))

logistic_precision_curve, logistic_recall_curve, _ = precision_recall_curve(
    y_test,
    logistic_probabilities,
)
random_forest_precision_curve, random_forest_recall_curve, _ = precision_recall_curve(
    y_test,
    random_forest_probabilities,
)

logistic_avg_precision = average_precision_score(y_test, logistic_probabilities)
random_forest_avg_precision = average_precision_score(
    y_test,
    random_forest_probabilities,
)

sns.set_style("whitegrid")
plt.figure(figsize=(9, 6))
plt.plot(
    logistic_recall_curve,
    logistic_precision_curve,
    color="royalblue",
    linewidth=2,
    label=f"Logistic Regression (AP={logistic_avg_precision:.4f})",
)
plt.plot(
    random_forest_recall_curve,
    random_forest_precision_curve,
    color="firebrick",
    linewidth=2,
    label=f"Random Forest (AP={random_forest_avg_precision:.4f})",
)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("pr_curve_comparison.png", dpi=300)
plt.close()


def bootstrap_metric_intervals(y_true, y_pred, iterations=1000, random_state=42):
    random_generator = np.random.default_rng(random_state)
    y_true_array = np.array(y_true)
    y_pred_array = np.array(y_pred)
    sample_size = len(y_true_array)

    f1_scores = np.zeros(iterations)
    precision_scores = np.zeros(iterations)
    recall_scores = np.zeros(iterations)

    for iteration in range(iterations):
        sample_indices = random_generator.integers(0, sample_size, sample_size)
        sample_y_true = y_true_array[sample_indices]
        sample_y_pred = y_pred_array[sample_indices]

        f1_scores[iteration] = f1_score(
            sample_y_true,
            sample_y_pred,
            pos_label=1,
            zero_division=0,
        )
        precision_scores[iteration] = precision_score(
            sample_y_true,
            sample_y_pred,
            pos_label=1,
            zero_division=0,
        )
        recall_scores[iteration] = recall_score(
            sample_y_true,
            sample_y_pred,
            pos_label=1,
            zero_division=0,
        )

    return {
        "f1_lower": np.percentile(f1_scores, 2.5),
        "f1_upper": np.percentile(f1_scores, 97.5),
        "precision_lower": np.percentile(precision_scores, 2.5),
        "precision_upper": np.percentile(precision_scores, 97.5),
        "recall_lower": np.percentile(recall_scores, 2.5),
        "recall_upper": np.percentile(recall_scores, 97.5),
    }


logistic_intervals = bootstrap_metric_intervals(
    y_test,
    logistic_predictions,
    iterations=1000,
    random_state=42,
)
random_forest_intervals = bootstrap_metric_intervals(
    y_test,
    random_forest_predictions,
    iterations=1000,
    random_state=42,
)

comparison_rows = [
    {
        "Model": "Logistic Regression",
        "Precision": precision_score(
            y_test,
            logistic_predictions,
            pos_label=1,
            zero_division=0,
        ),
        "Recall": recall_score(
            y_test,
            logistic_predictions,
            pos_label=1,
            zero_division=0,
        ),
        "F1 Score": f1_score(
            y_test,
            logistic_predictions,
            pos_label=1,
            zero_division=0,
        ),
        "Avg Precision": logistic_avg_precision,
        "F1 CI Lower": logistic_intervals["f1_lower"],
        "F1 CI Upper": logistic_intervals["f1_upper"],
    },
    {
        "Model": "Random Forest",
        "Precision": precision_score(
            y_test,
            random_forest_predictions,
            pos_label=1,
            zero_division=0,
        ),
        "Recall": recall_score(
            y_test,
            random_forest_predictions,
            pos_label=1,
            zero_division=0,
        ),
        "F1 Score": f1_score(
            y_test,
            random_forest_predictions,
            pos_label=1,
            zero_division=0,
        ),
        "Avg Precision": random_forest_avg_precision,
        "F1 CI Lower": random_forest_intervals["f1_lower"],
        "F1 CI Upper": random_forest_intervals["f1_upper"],
    },
]

comparison_df = pd.DataFrame(comparison_rows)

print("\nModel Comparison Summary")
print("-" * 122)
print(
    f"{'Model':<22}"
    f"{'Precision':>14}"
    f"{'Recall':>14}"
    f"{'F1 Score':>14}"
    f"{'Avg Precision':>18}"
    f"{'F1 CI Lower':>18}"
    f"{'F1 CI Upper':>18}"
)
print("-" * 122)
for row in comparison_df.itertuples(index=False, name=None):
    print(
        f"{row[0]:<22}"
        f"{row[1]:>14.4f}"
        f"{row[2]:>14.4f}"
        f"{row[3]:>14.4f}"
        f"{row[4]:>18.4f}"
        f"{row[5]:>18.4f}"
        f"{row[6]:>18.4f}"
    )
print("-" * 122)

with open("logistic_model.pkl", "wb") as model_file:
    pickle.dump(logistic_model, model_file)

with open("random_forest_model.pkl", "wb") as model_file:
    pickle.dump(random_forest_model, model_file)

with open("scaler.pkl", "wb") as scaler_file:
    pickle.dump(scaler, scaler_file)
