import pandas as pd

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier

from pathlib import Path

import pickle
import json


# --------------------------
# Paths
# --------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"

MODELS = ROOT / "models"

MODELS.mkdir(exist_ok=True)

# --------------------------
# Load feature dataset
# --------------------------

df = pd.read_csv(
    DATA / "training_features.csv"
)

# --------------------------
# Features and Target
#
# transaction_id / customer_id are
# identifiers, never model inputs.
# --------------------------

ID_COLUMNS = [
    "transaction_id",
    "customer_id",
    "timestamp"
]

df["timestamp"] = pd.to_datetime(df["timestamp"])

X = df.drop(
    columns=ID_COLUMNS + ["fraud_label"]
)

y = df["fraud_label"]

# --------------------------
# Persist Feature Order
#
# The serving agents read this so the
# columns they build can never drift
# out of sync with the trained model.
# --------------------------

with open(
    MODELS / "feature_columns.json",
    "w"
) as f:
    json.dump(
        list(X.columns),
        f,
        indent=2
    )

# --------------------------
# Temporal Split
#
# Fraud is a time-ordered problem, so the
# model is trained on the past and tested
# on the future.
#
# A random split scatters a customer's
# transactions across both sides, letting
# the model learn a person in training and
# be scored on them in test. It also trains
# on December to predict January, which is
# not a thing production can do.
# --------------------------

TEST_FRACTION = 0.20

order = df["timestamp"].argsort()

cutoff = int(len(df) * (1 - TEST_FRACTION))

train_index = order[:cutoff]
test_index = order[cutoff:]

X_train = X.iloc[train_index]
y_train = y.iloc[train_index]

X_test = X.iloc[test_index]
y_test = y.iloc[test_index]

split_date = df["timestamp"].iloc[train_index].max()

print(
    "\nTrained through",
    split_date,
    "| tested on everything after"
)

# --------------------------
# Train Model
# --------------------------

model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    random_state=42
)

model.fit(X_train, y_train)

# --------------------------
# Save Model
# --------------------------

with open(
    MODELS / "xgboost_fraud_model.pkl",
    "wb"
) as f:
    pickle.dump(model, f)

print(
    "\nXGBoost model saved successfully."
)

# --------------------------
# Predict
# --------------------------

preds = model.predict(X_test)

all_probs = model.predict_proba(X)[:, 1]

result_df = df.copy()
result_df["xgboost_probability"] = all_probs

result_df.to_csv(
    DATA / "xgboost_results.csv",
    index=False
)

# --------------------------
# Evaluate
# --------------------------

print(
    "Accuracy:",
    accuracy_score(y_test, preds)
)

print(
    confusion_matrix(y_test, preds)
)

print(
    classification_report(
        y_test,
        preds
    )
)

importance = pd.DataFrame(
{
    "feature": X.columns,
    "importance": model.feature_importances_
})

print(
    importance.sort_values(
        "importance",
        ascending=False
    ).to_string(index=False)
)
