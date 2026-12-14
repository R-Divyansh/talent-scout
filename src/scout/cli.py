"""Command-line runner. Handles the pause: when the graph stops, ask the user, resume on the SAME thread."""
import json
import sys
import uuid

from langgraph.types import Command

from .graph import build_graph


def run(request: str, debug: bool = False) -> None:
    graph = build_graph()
    # max_concurrency limits parallel batch workers, so we do not hit Gemini's per-minute rate limit.
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 4}
    graph_input = {"request": request}

    while True:
        for update in graph.stream(graph_input, config, stream_mode="updates"):
            for node_name in update:
                if not node_name.startswith("__"):
                    print(f"  ... {node_name}")

        snapshot = graph.get_state(config)
        if not snapshot.next:
            break

        payload = snapshot.tasks[0].interrupts[0].value
        print("\nThe agent needs a few details:")
        answers = [input(f"  {i}. {q}\n     > ") for i, q in enumerate(payload["questions"], 1)]
        graph_input = Command(resume=answers)
        print()

    final = graph.get_state(config).values
    print("\n" + "=" * 60 + "\n")
    print(final["brief_markdown"])
    if debug:
        print("\n--- computed stats (debug) ---")
        print(json.dumps(final["stats"], indent=2, default=str))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit('Usage: python -m scout.cli "Data Analyst, Bangalore" [--debug]')
    run(args[0], debug="--debug" in sys.argv)