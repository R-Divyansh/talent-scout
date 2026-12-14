"""Run the REAL agent and save the outputs into samples/<folder>/.

Usage:
  python scripts/make_samples.py run1_clear "Data Analyst, Bangalore"
  python scripts/make_samples.py run2_ambiguous "Engineer, Texas"

If the agent pauses, it asks you in the terminal. Your answers are saved with the questions.
The plan-approval pause is switched off here, so the sample shows the clarifying pause only.
"""
import json
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.graph import build_graph


def main(folder: str, request: str) -> None:
    out = Path("samples") / folder
    out.mkdir(parents=True, exist_ok=True)

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 4}
    graph_input = {"request": request, "user_id": f"sample-{folder}", "require_plan_approval": False}

    node_order: list[str] = []
    asked: list[dict] = []          # every question with the answer you typed

    while True:
        for update in graph.stream(graph_input, config, stream_mode="updates"):
            for node in update:
                if not node.startswith("__"):
                    node_order.append(node)
                    print("  ...", node)
        snap = graph.get_state(config)
        interrupts = snap.tasks[0].interrupts if snap.tasks else ()
        if not interrupts:
            break
        payload = interrupts[0].value
        answers = []
        print(f"\nThe agent asks (round {payload['round']}):")
        for q in payload["questions"]:
            a = input(f"  {q}\n  > ")
            answers.append(a)
            asked.append({"round": payload["round"], "question": q, "answer": a})
        graph_input = Command(resume=answers)

    final = graph.get_state(config).values
    (out / "brief.json").write_text(json.dumps(final["brief"], indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "brief.md").write_text(final["brief_markdown"], encoding="utf-8")
    (out / "questions.json").write_text(json.dumps(asked, indent=2, ensure_ascii=False), encoding="utf-8")

    log = [
        f"Request: {request}",
        "",
        "Node order:",
        *[f"  {i}. {n}" for i, n in enumerate(node_order, 1)],
        "",
        "Run notes:",
        *[f"  - {n}" for n in final.get("run_notes", [])],
        "",
        "Errors:",
        *([f"  - {e}" for e in final.get("errors", [])] or ["  (none)"])
    ]
    (out / "run_log.txt").write_text("\n".join(log), encoding="utf-8")
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit('Usage: python scripts/make_samples.py <folder> "<request>"')
    main(sys.argv[1], sys.argv[2])