from langgraph_workflow.workflow import graph

state = {
    "transaction_id": "RF00183"
}

result = graph.invoke(state)

profile = result.get("customer_profile") or {}

print("=" * 58)
print("TRANSACTION LAYER   (real time, at checkout)")
print("=" * 58)
print("Transaction   :", result["transaction_id"])
print("Customer      :", result["customer_id"])
print("XGBoost       :", result["xgboost_score"])
print("Anomaly       :", result["anomaly_score"])
print("Graph Risk    :", result["graph_risk_score"])
print("Final Risk    :", result["final_risk_score"])
print("Risk Level    :", result["risk_level"])
print("Decision      :", result["recommendation"])

print()
print("=" * 58)
print("CUSTOMER LAYER      (account level, by typology)")
print("=" * 58)
print("Txn fraud     :", profile.get("txn_fraud_score"))
print("Return abuse  :", profile.get("return_abuse_score"))
print("Fraud ring    :", profile.get("ring_score"))
print("Customer Risk :", result.get("customer_risk_score"),
      f"({result.get('customer_risk_level')})")
print("Driver        :", profile.get("primary_driver"))
print("Action        :", result.get("customer_action"))

print()
print("=" * 58)
print("INVESTIGATOR CASE NOTE")
print("=" * 58)
print(result["explanation"])
