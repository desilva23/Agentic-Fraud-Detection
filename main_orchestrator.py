import json

from orchestrator.workflow import orchestrator
from integrations import registry

import pandas as pd


def show(result):

    print("-" * 62)
    print(
        f"{result['event_type'].upper():12s}",
        result.get("transaction_id")
        or result.get("return_id")
    )

    case = result["case"]

    if result["event_type"] == "transaction":
        print(
            f"  risk {case['final_risk_score']:>6} "
            f"({case['risk_level']})   "
            f"checkout: {case['recommendation']}"
        )
    else:
        print(
            f"  return risk {case['return_risk_score']:>6}   "
            f"counter: {case['return_decision']}"
        )

    print(f"  account: {case.get('customer_action')}")
    print(
        f"  severity: {result['severity']}"
        f"   routed by: {result.get('decided_by')}"
    )

    if result.get("rationale"):
        print(f"    \"{result['rationale']}\"")

    for reason in result["reasons"]:
        print(f"    - {reason}")

    if not result["delivery_log"]:
        print("  no notification required")
        return

    for entry in result["delivery_log"]:
        target = entry["payload"]
        if entry["channel"] == "jira":
            detail = target["summary"]
        elif entry["channel"] == "email":
            detail = (
                f"{target['group']} -> "
                f"{target['to'] or 'no recipients'}"
            )
        else:
            detail = target["text"]

        print(
            f"  [{entry['channel']:>5}] "
            f"{entry['status']:<8} {detail}"
        )


print("Channel status:")
print(json.dumps(registry.channel_status(), indent=2))
print()

tx = pd.read_csv("data/transactions.csv")
risk = pd.read_csv("data/final_risk_scores.csv")
returns = pd.read_csv("data/return_results.csv")

worst_ring = (
    risk.merge(
        tx[["transaction_id", "fraud_type"]],
        on="transaction_id"
    )
    .query("fraud_type == 'FRAUD_RING'")
    .sort_values("final_risk_score", ascending=False)
    .transaction_id.iloc[0]
)

clean = (
    risk.sort_values("final_risk_score")
    .transaction_id.iloc[0]
)

worst_return = (
    returns[returns.return_abuse == 1]
    .sort_values("return_risk_score", ascending=False)
    .return_id.iloc[0]
)

events = [
    {"transaction_id": worst_ring},
    {"transaction_id": clean},
    {"return_id": worst_return}
]

for event in events:
    show(orchestrator.invoke(event))

print("-" * 62)
