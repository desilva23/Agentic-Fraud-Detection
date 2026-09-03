from langgraph.graph import StateGraph
from langgraph.graph import END

from langgraph_workflow.state import FraudState

from langgraph_workflow.node import (
    feature_loader_node,
    xgboost_node,
    anomaly_node,
    graph_node,
    risk_node,
    customer_rollup_node,
    explain_node,
    decision_node
)

# ---------------------------------------
# Create Graph
# ---------------------------------------

builder = StateGraph(FraudState)

# ---------------------------------------
# Nodes
# ---------------------------------------

builder.add_node(
    "feature_loader",
    feature_loader_node
)

builder.add_node(
    "xgboost",
    xgboost_node
)

builder.add_node(
    "anomaly",
    anomaly_node
)

builder.add_node(
    "graph",
    graph_node
)

builder.add_node(
    "risk",
    risk_node
)

builder.add_node(
    "customer_rollup",
    customer_rollup_node
)

builder.add_node(
    "explain",
    explain_node
)

builder.add_node(
    "decision",
    decision_node
)

# ---------------------------------------
# Entry Point
# ---------------------------------------

builder.set_entry_point(
    "feature_loader"
)

# ---------------------------------------
# Workflow Edges
# ---------------------------------------

builder.add_edge(
    "feature_loader",
    "xgboost"
)

builder.add_edge(
    "xgboost",
    "anomaly"
)

builder.add_edge(
    "anomaly",
    "graph"
)

builder.add_edge(
    "graph",
    "risk"
)

builder.add_edge(
    "risk",
    "decision"
)

builder.add_edge(
    "decision",
    "customer_rollup"
)

builder.add_edge(
    "customer_rollup",
    "explain"
)

builder.add_edge(
    "explain",
    END
)


# ---------------------------------------
# Compile Graph
# ---------------------------------------

graph = builder.compile()