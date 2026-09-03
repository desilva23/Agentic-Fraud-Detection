from langgraph_workflow.return_workflow import return_graph

state = {
    "return_id": "R000661"
}

result = return_graph.invoke(state)

profile = result.get("customer_profile") or {}
context = result.get("return_context") or {}
features = result.get("return_features") or {}

print("=" * 58)
print("RETURN COUNTER      (at refund request)")
print("=" * 58)
print("Return        :", result["return_id"])
print("Purchase      :", result["transaction_id"])
print("Customer      :", result["customer_id"])
print("Refund        :", f"{context.get('refund_amount', 0):,.0f}")
print("Days kept     :", context.get("days_to_return"))
print("Reason        :", context.get("return_reason"))
print("Return rate   :", f"{features.get('running_return_rate', 0):.0%}",
      f"(baseline {features.get('historical_return_rate', 0):.0%})")
print("Return Risk   :", result["return_risk_score"])
print("Decision      :", result["return_decision"])

print()
print("=" * 58)
print("CUSTOMER LAYER      (account level)")
print("=" * 58)
print("Customer Risk :", result.get("customer_risk_score"),
      f"({result.get('customer_risk_level')})")
print("Driver        :", profile.get("primary_driver"))
print("Action        :", result.get("customer_action"))

print()
print("=" * 58)
print("RETURNS INVESTIGATOR CASE NOTE")
print("=" * 58)
print(result["explanation"])
