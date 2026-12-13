"""Command-line runner. Handles the pause: when the graph stops, ask the user, resume on the SAME thread."""
import sys
import uuid

from langgraph.types import Command

from .graph import build_graph


def run(request: str) -> None:
    graph = build_graph()
    # The thread_id is the key the checkpointer saves this run under.
    # Same thread_id on the next call = continue the same paused run.
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    graph_input = {"request": request}

    while True:
        # stream_mode="updates" yields {node_name: what_that_node_returned} after each node
        for update in graph.stream(graph_input, config, stream_mode="updates"):
            for node_name in update:
                if not node_name.startswith("__"):
                    print(f"  ... {node_name}")

        snapshot = graph.get_state(config)
        if not snapshot.next:        # nothing left to run: the graph reached END
            break

        # The graph is paused. Read what it is asking.
        payload = snapshot.tasks[0].interrupts[0].value
        print("\nThe agent needs a few details:")
        answers = [input(f"  {i}. {q}\n     > ") for i, q in enumerate(payload["questions"], 1)]
        graph_input = Command(resume=answers)    # next loop iteration resumes the paused node
        print()

    final = graph.get_state(config).values
    print("\n" + "=" * 60 + "\n")
    print(final["brief_markdown"])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: python -m scout.cli "Data Analyst, Bangalore"')
    run(sys.argv[1])