"""Streamlit UI. It handles both pauses and shows live node progress."""
import json
import os
import sys
import uuid
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Talent Market Scout", layout="wide")   # must be the first st call

sys.path.insert(0, str(Path(__file__).parent / "src"))   # so the app runs without `pip install -e .`

# Streamlit Cloud keeps keys in st.secrets. Copy them into env vars so the rest of the code is unchanged.
try:
    for key in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GOOGLE_API_KEY", "GOOGLE_MODEL", "GOOGLE_FALLBACK_MODEL"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass   # no secrets file when running locally: .env is used instead

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.graph import build_graph

MAX_RUNS_PER_SESSION = 5   # protects your API quota on a public link


@st.cache_resource
def get_resources():
    """Built ONCE per server process. Streamlit reruns this script on every click, and a new
    MemorySaver each time would lose the paused run. The cache keeps the same checkpointer alive."""
    store = InMemoryStore()
    return build_graph(checkpointer=MemorySaver(), store=store), store


graph, store = get_resources()
ss = st.session_state
for key, default in (("thread_id", None), ("pending", None), ("final", None), ("log", []), ("runs", 0)):
    ss.setdefault(key, default)

# ---------------- sidebar: long-term memory ----------------
user_id = st.sidebar.text_input("User ID (for saved preferences)", value="demo-user")
item = store.get(("preferences", user_id), "prefs")
st.sidebar.markdown("**Saved preferences**")
st.sidebar.json(item.value if item else {})
st.sidebar.caption("Kept in server memory: cleared when the app restarts.")


def advance(graph_input) -> None:
    """Run the graph until it pauses or finishes, streaming node progress. Then record what happened."""
    config = {"configurable": {"thread_id": ss.thread_id}, "max_concurrency": 4}
    try:
        with st.status("Agent working...", expanded=True) as status:
            for update in graph.stream(graph_input, config, stream_mode="updates"):
                for node in update:
                    if not node.startswith("__"):
                        ss.log.append(node)
                        st.write(f"done: {node}")
            status.update(label="Agent paused or finished", state="complete")
    except Exception as exc:   # type only: exception text could contain URLs with keys
        st.error(f"The run failed ({type(exc).__name__}). Check the server logs and try again.")
        ss.pending = None
        return
    snap = graph.get_state(config)
    interrupts = snap.tasks[0].interrupts if snap.tasks else ()
    if interrupts:
        ss.pending, ss.final = interrupts[0].value, None
    else:
        ss.pending, ss.final = None, snap.values


# ---------------- main page ----------------
st.title("Talent Market Scout")
request = st.text_input("Hiring request", placeholder="Data Analyst, Bangalore")
review_plan = st.checkbox("Let me review the search plan before fetching", value=True)
c1, c2 = st.columns(2)

if c1.button("Start", disabled=ss.pending is not None or not request.strip()):
    if ss.runs >= MAX_RUNS_PER_SESSION:
        st.warning("Run limit reached for this session. Reload the page to continue.")
    else:
        ss.thread_id, ss.final, ss.pending, ss.log = str(uuid.uuid4()), None, None, []
        ss.runs += 1
        advance({"request": request, "user_id": user_id, "require_plan_approval": review_plan})
        st.rerun()

if c2.button("Start over"):
    ss.thread_id = ss.pending = ss.final = None
    ss.log = []
    st.rerun()

# ---------------- the pause: render whatever the graph is asking ----------------
p = ss.pending
if p and p["kind"] == "questions":
    st.subheader(f"A few questions (round {p['round']})")
    with st.form(f"q_{ss.thread_id}_{p['round']}"):
        answers = [st.text_input(q, key=f"a_{ss.thread_id}_{p['round']}_{i}") for i, q in enumerate(p["questions"])]
        if st.form_submit_button("Continue"):
            advance(Command(resume=answers))    # same thread_id: resumes the paused node
            st.rerun()

elif p and p["kind"] == "plan":
    plan = p["plan"]
    st.subheader("Review the search plan")
    with st.form(f"plan_{ss.thread_id}"):
        where = st.text_input("Location", plan["where"])
        country = st.text_input("Adzuna country code", plan["country"])
        titles = st.text_input("Title variants (comma separated)", ", ".join(plan["title_variants"]))
        days = st.number_input("Max days old", 1, 365, int(plan["max_days_old"]))
        b1, b2 = st.columns(2)
        go = b1.form_submit_button("Approve and search")
        stop = b2.form_submit_button("Cancel run")
    if go:
        new = {"where": where.strip(), "country": country.strip().lower(),
               "title_variants": [t.strip() for t in titles.split(",") if t.strip()], "max_days_old": int(days)}
        edits = {k: v for k, v in new.items() if v != plan[k]}    # send only what changed
        advance(Command(resume={"approved": True, "edits": edits}))
        st.rerun()
    if stop:
        advance(Command(resume={"approved": False, "edits": {}}))
        st.rerun()

# ---------------- the result ----------------
f = ss.final
if f:
    if f.get("plan_approved") is False:
        st.info("Run cancelled at plan approval. No brief was produced.")
    elif f.get("brief_markdown"):
        st.markdown(f["brief_markdown"])
        d1, d2 = st.columns(2)
        d1.download_button("Download JSON", json.dumps(f["brief"], indent=2), "brief.json", "application/json")
        d2.download_button("Download Markdown", f["brief_markdown"], "brief.md", "text/markdown")

if ss.log:
    with st.expander("Node log"):
        st.code("\n".join(ss.log))