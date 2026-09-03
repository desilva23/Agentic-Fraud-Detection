import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

from pathlib import Path

import joblib
import json

# -------------------------
# Paths
# -------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"

MODELS = ROOT / "models"

MODELS.mkdir(exist_ok=True)

# -------------------------
# Load Features
# -------------------------

df = pd.read_csv(
    DATA / "training_features.csv"
)

# -------------------------
# Features
#
# Same column order the XGBoost run
# recorded, so both models and both
# serving agents stay aligned.
# -------------------------

with open(
    MODELS / "feature_columns.json"
) as f:
    FEATURE_COLUMNS = json.load(f)

X = df[FEATURE_COLUMNS]

# -------------------------
# Temporal Split
#
# Fit on the training period only, then
# score everything. Fitting the detector
# and the scaler on the full file would let
# the test period shape its own baseline.
# -------------------------

df["timestamp"] = pd.to_datetime(df["timestamp"])

TEST_FRACTION = 0.20

order = df["timestamp"].argsort()

cutoff = int(len(df) * (1 - TEST_FRACTION))

fit_index = order[:cutoff]

# -------------------------
# Scale Features
# -------------------------

scaler = StandardScaler()

scaler.fit(X.iloc[fit_index])

X_scaled = scaler.transform(X)

# -------------------------
# Train Isolation Forest
# -------------------------

iso = IsolationForest(
    n_estimators=200,
    contamination=0.15,
    random_state=42
)

iso.fit(X_scaled[fit_index])

# -------------------------
# Predictions
# -------------------------

preds = iso.predict(X_scaled)

# convert
# -1 = anomaly
#  1 = normal

df["isolation_prediction"] = preds

df["isolation_prediction"] = (
    df["isolation_prediction"]
    .map({
        1: 0,
       -1: 1
    })
)

# -------------------------
# Anomaly Score
# -------------------------

scores = iso.decision_function(
    X_scaled
)

df["anomaly_score"] = (
    scores.max() - scores
)

# -------------------------
# Persist Normalisation
#
# The serving agent used to carry this
# as a hard-coded literal, which went
# stale the moment the model changed.
# -------------------------

with open(
    MODELS / "anomaly_norm.json",
    "w"
) as f:
    json.dump(
        {
            "max_decision": float(scores.max()),
            "min_decision": float(scores.min())
        },
        f,
        indent=2
    )

# -------------------------
# Save Results
# -------------------------

df.to_csv(
    DATA / "isolation_results.csv",
    index=False
)

joblib.dump(
    iso,
    MODELS / "isolation_forest.pkl"
)

joblib.dump(
    scaler,
    MODELS / "isolation_scaler.pkl"
)

print(
    df["isolation_prediction"]
    .value_counts()
)

print(
    "\nModel Saved Successfully"
)

print(
    classification_report(
        df["fraud_label"],
        df["isolation_prediction"]
    )
)

print(
    df["anomaly_score"]
    .describe()
)

print(
    "\nmax_decision :",
    round(float(scores.max()), 6)
)
