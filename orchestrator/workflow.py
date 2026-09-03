
# orchestrator/workflow.py
#
# One entry point in front of everything.
#
# An event arrives, gets routed to whichever
# scoring workflow applies, and the decisions
# that come back are turned into work for
# actual people. Without this last step the
# pipeline produces verdicts nobody ever sees.

from langgraph.graph import StateGraph, END

from orchestrator.state import OrchestratorState

from orchestrator.nodes import (
    classify_node,
    route_event,
    score_transaction_node,
    score_return_node,
    plan_node,
    dispatch_node
)

builder = StateGraph(OrchestratorState)

builder.add_node("classify", classify_node)
builder.add_node("score_transaction", score_transaction_node)
builder.add_node("score_return", score_return_node)
builder.add_node("plan", plan_node)
builder.add_node("dispatch", dispatch_node)

builder.set_entry_point("classify")

builder.add_conditional_edges(
    "classify",
    route_event,
    {
        "transaction": "score_transaction",
        "return": "score_return"
    }
)

builder.add_edge("score_transaction", "plan")
builder.add_edge("score_return", "plan")
builder.add_edge("plan", "dispatch")
builder.add_edge("dispatch", END)

orchestrator = builder.compile()
