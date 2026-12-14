"""Wires nodes and edges into the StateGraph."""
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import analysis, nodes
from .state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)

    g.add_node("intake", nodes.intake)
    g.add_node("assess_clarity", nodes.assess_clarity)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("fetch_postings", nodes.fetch_postings)
    g.add_node("check_enough", nodes.check_enough)
    g.add_node("broaden_search", nodes.broaden_search)
    g.add_node("prepare_batches", analysis.prepare_batches)
    g.add_node("analyse_batch", analysis.analyse_batch)     # runs once per batch, in parallel
    g.add_node("compute_stats", analysis.compute_stats)
    g.add_node("write_brief", analysis.write_brief)
    g.add_node("render", analysis.render)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_clarity")
    g.add_edge("clarify", "assess_clarity")
    g.add_edge("plan_search", "fetch_postings")
    g.add_edge("fetch_postings", "check_enough")
    g.add_edge("broaden_search", "fetch_postings")
    g.add_edge("analyse_batch", "compute_stats")   # waits for ALL parallel workers, then runs once
    g.add_edge("compute_stats", "write_brief")
    g.add_edge("write_brief", "render")
    g.add_edge("render", END)

    g.add_conditional_edges("assess_clarity", nodes.route_after_clarity_check,
                            {"clarify": "clarify", "plan_search": "plan_search"})
    g.add_conditional_edges("check_enough", nodes.route_after_check,
                            {"prepare_batches": "prepare_batches", "broaden_search": "broaden_search"})
    # Send fan-out: the router returns a list of Send objects (or "compute_stats" if there is nothing to analyse)
    g.add_conditional_edges("prepare_batches", analysis.fan_out_batches, ["analyse_batch", "compute_stats"])

    return g.compile(checkpointer=checkpointer or MemorySaver())


if __name__ == "__main__":
    mermaid = build_graph().get_graph().draw_mermaid()
    Path("docs").mkdir(exist_ok=True)
    Path("docs/graph.md").write_text(f"# Agent graph\n\n```mermaid\n{mermaid}\n```\n", encoding="utf-8")
    print("Wrote docs/graph.md")