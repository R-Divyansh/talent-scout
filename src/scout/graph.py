"""Wires nodes and edges into the StateGraph."""
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from . import analysis, nodes
from .state import ScoutState


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)

    g.add_node("intake", nodes.intake)
    g.add_node("assess_clarity", nodes.assess_clarity)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("approve_plan", nodes.approve_plan)            # second pause
    g.add_node("fetch_postings", nodes.fetch_postings)
    g.add_node("check_enough", nodes.check_enough)
    g.add_node("broaden_search", nodes.broaden_search)
    g.add_node("prepare_batches", analysis.prepare_batches)
    g.add_node("analyse_batch", analysis.analyse_batch)
    g.add_node("compute_stats", analysis.compute_stats)
    g.add_node("write_brief", analysis.write_brief)
    g.add_node("render", analysis.render)
    g.add_node("save_preferences", nodes.save_preferences)    # long-term memory write

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_clarity")
    g.add_edge("clarify", "assess_clarity")
    g.add_edge("plan_search", "approve_plan")
    g.add_edge("fetch_postings", "check_enough")
    g.add_edge("broaden_search", "fetch_postings")
    g.add_edge("analyse_batch", "compute_stats")
    g.add_edge("compute_stats", "write_brief")
    g.add_edge("write_brief", "render")
    g.add_edge("render", "save_preferences")
    g.add_edge("save_preferences", END)

    g.add_conditional_edges("assess_clarity", nodes.route_after_clarity_check,
                            {"clarify": "clarify", "plan_search": "plan_search"})
    g.add_conditional_edges("approve_plan", nodes.route_after_approval,
                            {"fetch_postings": "fetch_postings", "end": END})
    g.add_conditional_edges("check_enough", nodes.route_after_check,
                            {"prepare_batches": "prepare_batches", "broaden_search": "broaden_search"})
    g.add_conditional_edges("prepare_batches", analysis.fan_out_batches, ["analyse_batch", "compute_stats"])

    # checkpointer = short-term memory (one run, resumable). store = long-term memory (across runs).
    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store or InMemoryStore())


if __name__ == "__main__":
    mermaid = build_graph().get_graph().draw_mermaid()
    Path("docs").mkdir(exist_ok=True)
    Path("docs/graph.md").write_text(f"# Agent graph\n\n```mermaid\n{mermaid}\n```\n", encoding="utf-8")
    print("Wrote docs/graph.md")