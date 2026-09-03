from langgraph.graph import StateGraph
from langgraph.graph import END

from langgraph_workflow.return_state import ReturnState

from langgraph_workflow.return_node import (
    return_loader_node,
    return_score_node,
    customer_context_node,
    return_decision_node,
    explain_return_node
)

# ---------------------------------------
# Return Counter Workflow
#
# A separate entry point from the checkout
# workflow. It is triggered when a refund
# is requested, and it sees evidence that
# did not exist at purchase time.
# ---------------------------------------

builder = StateGraph(ReturnState)

builder.add_node("return_loader", return_loader_node)
builder.add_node("return_score", return_score_node)
builder.add_node("customer_context", customer_context_node)
builder.add_node("return_decision", return_decision_node)
builder.add_node("explain", explain_return_node)

builder.set_entry_point("return_loader")

builder.add_edge("return_loader", "return_score")
builder.add_edge("return_score", "customer_context")
builder.add_edge("customer_context", "return_decision")
builder.add_edge("return_decision", "explain")
builder.add_edge("explain", END)

return_graph = builder.compile()
