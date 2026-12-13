"""Wires nodes and edges into the StateGraph."""
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)

    # Nodes (NOTE: a node name may not equal a state key, which is why we have write_brief, not brief)
    g.add_node("intake", nodes.intake)
    g.add_node("assess_clarity", nodes.assess_clarity)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("fetch_postings", nodes.fetch_postings)
    g.add_node("check_enough", nodes.check_enough)
    g.add_node("broaden_search", nodes.broaden_search)
    g.add_node("analyse", nodes.analyse)
    g.add_node("write_brief", nodes.write_brief)
    g.add_node("render", nodes.render)

    # Fixed edges
    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_clarity")
    g.add_edge("clarify", "assess_clarity")      # loop back: a vague answer gets caught
    g.add_edge("plan_search", "fetch_postings")
    g.add_edge("fetch_postings", "check_enough")
    g.add_edge("broaden_search", "fetch_postings")   # loop back: fetch again with the wider plan
    g.add_edge("analyse", "write_brief")
    g.add_edge("write_brief", "render")
    g.add_edge("render", END)

    # Conditional edges: the two routing decisions live HERE, visible in the graph
    g.add_conditional_edges(
        "assess_clarity", nodes.route_after_clarity_check,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    g.add_conditional_edges(
        "check_enough", nodes.route_after_check,
        {"analyse": "analyse", "broaden_search": "broaden_search"},
    )

    # The checkpointer is what makes pause/resume possible
    return g.compile(checkpointer=checkpointer or MemorySaver())


if __name__ == "__main__":
    # python -m scout.graph   -> writes docs/graph.md
    mermaid = build_graph().get_graph().draw_mermaid()
    Path("docs").mkdir(exist_ok=True)
    Path("docs/graph.md").write_text(f"# Agent graph\n\n```mermaid\n{mermaid}\n```\n", encoding="utf-8")
    print("Wrote docs/graph.md")