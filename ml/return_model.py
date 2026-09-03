
# ml/return_model.py
#
# Supervised model for the return counter.

import pandas as pd

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score

from xgboost import XGBClassifier

from pathlib import Path

import pickle
import json

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"

MODELS = ROOT / "models"

MODELS.mkdir(exist_ok=True)

df = pd.read_csv(DATA / "return_features.csv")

ID_COLUMNS = [
    "return_id",
    "transaction_id",
    "customer_id",
    "return_time"
]

df["return_time"] = pd.to_datetime(df["return_time"])

X = df.drop(
    columns=ID_COLUMNS + ["return_abuse"]
)

y = df["return_abuse"]

with open(
    MODELS / "return_feature_columns.json",
    "w"
) as f:
    json.dump(list(X.columns), f, indent=2)

# Trained on past returns, tested on later
# ones, for the same reason as the
# transaction model.

TEST_FRACTION = 0.20

order = df["return_time"].argsort()

cutoff = int(len(df) * (1 - TEST_FRACTION))

X_train = X.iloc[order[:cutoff]]
y_train = y.iloc[order[:cutoff]]

X_test = X.iloc[order[cutoff:]]
y_test = y.iloc[order[cutoff:]]

print(
    "\nTrained through",
    df["return_time"].iloc[order[:cutoff]].max()
)

# Smaller and shallower than the
# transaction model: this dataset is
# under 2000 rows.

model = XGBClassifier(
    n_estimators=120,
    max_depth=4,
    learning_rate=0.1,
    random_state=42
)

model.fit(X_train, y_train)

with open(
    MODELS / "return_model.pkl",
    "wb"
) as f:
    pickle.dump(model, f)

preds = model.predict(X_test)

probs = model.predict_proba(X_test)[:, 1]

print("\nReturn abuse model\n")

print(confusion_matrix(y_test, preds))

print(
    classification_report(
        y_test,
        preds,
        target_names=["legitimate", "abusive"]
    )
)

print(
    "ROC AUC:",
    round(roc_auc_score(y_test, probs), 4)
)

result_df = df.copy()

result_df["return_abuse_probability"] = (
    model.predict_proba(X)[:, 1]
)

result_df["return_risk_score"] = (
    result_df["return_abuse_probability"] * 100
).round(2)

result_df.to_csv(
    DATA / "return_results.csv",
    index=False
)

importance = pd.DataFrame(
    {
        "feature": X.columns,
        "importance": model.feature_importances_
    }
)

print()
print(
    importance.sort_values(
        "importance",
        ascending=False
    ).to_string(index=False)
)

print("\nreturn_model.pkl saved.")
