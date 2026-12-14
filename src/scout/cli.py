"""Command-line runner. Handles BOTH pauses and resumes on the SAME thread."""
import json
import sys
import uuid

from langgraph.types import Command

from .graph import build_graph

PLAN_FIELDS = ("country", "where", "title_variants", "max_days_old")


def ask_questions(payload: dict) -> list[str]:
    print("\nThe agent needs a few details:")
    return [input(f"  {i}. {q}\n     > ") for i, q in enumerate(payload["questions"], 1)]


def ask_plan_decision(plan: dict) -> dict:
    print("\nProposed search plan:")
    for key in PLAN_FIELDS:
        print(f"  {key}: {plan[key]}")
    choice = input("  [Enter]=approve, e=edit, c=cancel > ").strip().lower()
    if choice == "c":
        return {"approved": False, "edits": {}}
    edits = {}
    if choice == "e":
        for key in PLAN_FIELDS:
            raw = input(f"  {key} [{plan[key]}] (Enter keeps it; title_variants is comma separated) > ").strip()
            if raw:
                edits[key] = raw          # raw strings are fine: approve_plan validates and converts
    return {"approved": True, "edits": edits}


def run(request: str, debug: bool = False, auto_approve: bool = False, user_id: str = "default") -> None:
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 2}
    graph_input = {"request": request, "user_id": user_id, "require_plan_approval": not auto_approve}

    while True:
        for update in graph.stream(graph_input, config, stream_mode="updates"):
            for node_name in update:
                if not node_name.startswith("__"):
                    print(f"  ... {node_name}")

        snapshot = graph.get_state(config)
        interrupts = snapshot.tasks[0].interrupts if snapshot.tasks else ()
        if not interrupts:               # nothing paused: the graph reached END
            break

        payload = interrupts[0].value
        if payload["kind"] == "plan":
            graph_input = Command(resume=ask_plan_decision(payload["plan"]))
        else:
            graph_input = Command(resume=ask_questions(payload))
        print()

    final = graph.get_state(config).values
    print("\n" + "=" * 60 + "\n")
    if not final.get("plan_approved", True):
        print("Run cancelled at plan approval. No brief was produced.")
        return
    print(final["brief_markdown"])
    if debug:
        print("\n--- computed stats (debug) ---")
        print(json.dumps(final["stats"], indent=2, default=str))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit('Usage: python -m scout.cli "Data Analyst, Bangalore" [--debug] [--auto-approve]')
    run(args[0], debug="--debug" in sys.argv, auto_approve="--auto-approve" in sys.argv)