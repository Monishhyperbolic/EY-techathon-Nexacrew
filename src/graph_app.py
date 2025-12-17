# src/graph_app.py
from langchain_community.chat_models import ChatOllama
from langgraph.graph import StateGraph, END
from src.graph_state import GraphState
from src.agents.clinical_agent import analyze_clinical_trials
from src.report_generator import generate_pdf_report
from src.agents.clinical_agent import analyze_clinical_trials_wrapper
from src.agents.iqvia_agent import analyze_iqvia_market_wrapper
from datetime import datetime
from src.agents.exim_agent import analyze_exim_trade_wrapper
from datetime import datetime
from src.agents.clinical_agent import analyze_clinical_trials_wrapper
from src.agents.iqvia_agent import analyze_iqvia_market_wrapper
from src.agents.iqvia_agent import analyze_iqvia_market_from_filters
from src.agents.exim_agent import analyze_exim_trade_from_params

from datetime import datetime
import uuid
import json

# --------------------------
# Logging
# --------------------------
import logging
import os
import logging
logger = logging.getLogger(__name__)

os.makedirs("logs", exist_ok=True)  # optional: ensure logs folder exists

logging.basicConfig(
    level=logging.INFO,  # change to DEBUG for verbose output
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("graph_app")

# optional file logging (uncomment if you want file logs)
# fh = logging.FileHandler("logs/run.log")
# fh.setLevel(logging.DEBUG)
# fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
# logging.getLogger().addHandler(fh)

# LLM for Planner + Synthesizer
llm = ChatOllama(model="llama3.2", temperature=0.3)


# --------------------------
# Planner node
# --------------------------
def planner_node(state: GraphState) -> GraphState:
    """
    Planner: produces a JSON plan (plan_id, steps, timeout_seconds).
    Steps are list of {"agent": "<name>", "params": {...}, "priority": <int>}.
    Stores plan in state.plan and plan_created_at timestamp.
    """
    prompt = f"""
You are a planning assistant. Given a user query, produce a JSON plan listing which worker agents to call,
their parameters, and priorities.

Return ONLY valid JSON with keys: plan_id (string), steps (list of {{agent, params, priority}}), timeout_seconds (int).

User query: {state.user_query}
Available agents: iqvia, exim, patent, clinical, internal

Rules:
- You can choose any subset of agents (including all or none).
- For each step include params dictionary (may be empty).
- Set timeout_seconds to ~30 for prototype.
- Do not include any extra text.
"""
    try:
        resp = llm.invoke(prompt)
        text = resp.content.strip()
        plan = json.loads(text)
    except Exception:
        # fallback default plan
        plan = {
            "plan_id": f"plan-{uuid.uuid4().hex[:8]}",
            "steps": [
                {"agent": "iqvia", "params": {"therapy_area": "Respiratory", "country": "India", "year": 2024}, "priority": 1},
                {"agent": "exim", "params": {"api": "Salmeterol", "country": "India", "year_range": [2021, 2024]}, "priority": 2},
            ],
            "timeout_seconds": 30,
        }

    state.plan = plan
    state.plan_created_at = datetime.utcnow().isoformat()
    state.messages.append({"role": "system", "content": f"Planner: created plan {plan.get('plan_id')}."})

    # log plan for traceability
    logger.info("PLANNER: created plan_id=%s", plan.get("plan_id"))
    logger.info("PLANNER: to_call (steps) = %s", [s.get("agent") for s in plan["steps"]])
    logger.debug("PLANNER: step_params = %s", plan.get("params"))

    return state



# --------------------------
# Dispatcher node
# --------------------------
def dispatcher_node(state: GraphState) -> GraphState:
    """
    Dispatcher: reads state.plan and populates:
      - state.to_call: ordered list of agent names
      - state.step_params: mapping agent -> params
      - state.agent_status: mapping agent -> {status, started_at, finished_at, error}
    This node doesn't choose which worker to run next; routing is handled by route_from_dispatcher.
    """
    plan = getattr(state, "plan", None)
    if not plan:
        state.messages.append({"role": "system", "content": "Dispatcher: no plan found."})
        return state

    steps = plan.get("steps", [])
    steps_sorted = sorted(steps, key=lambda s: s.get("priority", 99))
    to_call = []
    step_params = {}
    agent_status = getattr(state, "agent_status", {}) or {}

    for s in steps_sorted:
        ag = s.get("agent")
        if not ag:
            continue
        to_call.append(ag)
        step_params[ag] = s.get("params", {})
        if ag not in agent_status:
            agent_status[ag] = {"status": "pending", "started_at": None, "finished_at": None, "error": None}

    state.to_call = to_call
    state.step_params = step_params
    state.agent_status = agent_status
    logger.info("DISPATCHER: to_call=%s", to_call)
    logger.debug("DISPATCHER: step_params=%s", step_params)
    logger.debug("DISPATCHER: agent_status=%s", agent_status)
    state.messages.append({"role": "system", "content": f"Dispatcher: to_call={to_call}."})
    return state


# --------------------------
# Worker nodes (gated by dispatcher plan)
# --------------------------
def iqvia_agent_node(state: GraphState) -> GraphState:
    agent = "iqvia"

    # If master did not request this agent, skip
    if not getattr(state, "to_call", None) or agent not in state.to_call:
        return state

    # If already finished or failed, skip
    status = (state.agent_status or {}).get(agent, {})
    if status.get("status") in ("finished", "error"):
        return state

    try:
        # mark start
        logger.info("AGENT START: iqvia")
        state.agent_status.setdefault(agent, {})
        state.agent_status[agent]["started_at"] = datetime.utcnow().isoformat()
        state.agent_status[agent]["status"] = "running"

        # retrieve structured params sent by master planner
        params = (state.step_params or {}).get(agent, {})

        # ---- USE NEW DISPATCHER WRAPPER ----
        result = analyze_iqvia_market_wrapper(params)

        state.iqvia_summary = result["summary"]
        state.iqvia_table = result["table"]
        state.iqvia_provenance = result["provenance"]
        logger.info("AGENT FINISH: iqvia rows=%d", len(state.iqvia_table))
        # complete status
        state.agent_status[agent].update({
            "finished_at": datetime.utcnow().isoformat(),
            "status": "finished"
        })
        state.messages.append({"role": "system", "content": "IQVIA Agent: analysis complete."})

    except Exception as e:
        state.agent_status[agent].update({
            "finished_at": datetime.utcnow().isoformat(),
            "status": "error",
            "error": str(e)
        })
        state.iqvia_summary = f"IQVIA Agent failed: {e}"
        state.iqvia_table = []
        state.iqvia_provenance = {"source": "iqvia_agent", "error": str(e)}
        state.messages.append({"role": "system", "content": f"IQVIA Agent error: {e}"})

    return state


def exim_agent_node(state: GraphState) -> GraphState:
    agent = "exim"

    # gate: only run if dispatcher/planner requested it
    if not getattr(state, "to_call", None) or agent not in state.to_call:
        return state

    # skip if already finished/errored
    status = (state.agent_status or {}).get(agent, {})
    if status.get("status") in ("finished", "error"):
        return state

    try:
        logger.info("AGENT START: exim")
        state.agent_status.setdefault(agent, {})["started_at"] = datetime.utcnow().isoformat()
        state.agent_status[agent]["status"] = "running"

        params = (getattr(state, "step_params", {}) or {}).get(agent, {})
        # call the dispatcher wrapper
        result = analyze_exim_trade_wrapper(params)

        state.exim_summary = result.get("summary", "")
        state.exim_table = result.get("table", [])
        state.exim_provenance = result.get("provenance", {"params": params})

        state.agent_status[agent].update({"finished_at": datetime.utcnow().isoformat(), "status": "finished"})
        state.messages.append({"role": "system", "content": "EXIM Agent: analysis complete."})
        logger.info("AGENT FINISH: exim rows=%d", len(state.exim_table))
    except Exception as e:
        state.agent_status[agent].update({"finished_at": datetime.utcnow().isoformat(), "status": "error", "error": str(e)})
        state.exim_summary = f"EXIM Agent failed: {e}"
        state.exim_table = []
        state.exim_provenance = {"source": "exim_agent", "error": str(e)}
        state.messages.append({"role": "system", "content": f"EXIM Agent error: {e}"})
    return state

from src.agents.patent_agent import analyze_patent_landscape_wrapper
def patent_agent_node(state: GraphState) -> GraphState:
    agent = "patent"

    # gate: only run if dispatcher requested
    if not getattr(state, "to_call", None) or agent not in state.to_call:
        return state

    status = (state.agent_status or {}).get(agent, {})
    if status.get("status") in ("finished", "error"):
        return state

    try:
        logger.info("AGENT START: patent")
        state.agent_status.setdefault(agent, {})["started_at"] = datetime.utcnow().isoformat()
        state.agent_status[agent]["status"] = "running"

        params = (getattr(state, "step_params", {}) or {}).get(agent, {})

        # fallback mapping from IQVIA if molecule missing
        molecule = params.get("molecule_or_keyword")
        if not molecule and getattr(state, "iqvia_table", None):
            top_ind = state.iqvia_table[0].get("indication") if state.iqvia_table else None
            if top_ind and "asthma" in str(top_ind).lower():
                molecule = "Salmeterol"
            elif top_ind and "copd" in str(top_ind).lower():
                molecule = "Tiotropium"
            else:
                molecule = molecule or None
            # ensure params includes chosen molecule so provenance is clear
            params = {**params, "molecule_or_keyword": molecule}

        # ensure default country/lookahead if missing
        params.setdefault("country", "India")
        params.setdefault("lookahead_years", 5)

        result = analyze_patent_landscape_wrapper(params)

        state.patent_summary = result.get("summary", "")
        state.patent_table = result.get("table", [])
        state.patent_provenance = result.get("provenance", {"params": params})
        logger.info("AGENT FINISH: patent rows=%d", len(state.patent_table))
        state.agent_status[agent].update({"finished_at": datetime.utcnow().isoformat(), "status": "finished"})
        state.messages.append({"role": "system", "content": f"Patent Agent: analysis complete for molecule={params.get('molecule_or_keyword')}."})
    except Exception as e:
        state.agent_status[agent].update({"finished_at": datetime.utcnow().isoformat(), "status": "error", "error": str(e)})
        state.patent_summary = f"Patent Agent failed: {e}"
        state.patent_table = []
        state.patent_provenance = {"source": "patent_agent", "error": str(e)}
        state.messages.append({"role": "system", "content": f"Patent Agent error: {e}"})
    return state



def clinical_agent_node(state: GraphState) -> GraphState:
    agent = "clinical"

    # gate: only run if dispatcher/planner requested
    if not getattr(state, "to_call", None) or agent not in state.to_call:
        return state

    # skip if already finished or errored
    status = (state.agent_status or {}).get(agent, {})
    if status.get("status") in ("finished", "error"):
        return state

    try:
        logger.info("AGENT START: clinical")
        state.agent_status.setdefault(agent, {})["started_at"] = datetime.utcnow().isoformat()
        state.agent_status[agent]["status"] = "running"

        params = (getattr(state, "step_params", {}) or {}).get(agent, {})
        # call wrapper
        result = analyze_clinical_trials_wrapper(params)

        state.clinical_summary = result.get("summary", "")
        state.clinical_table = result.get("table", [])
        state.clinical_provenance = result.get("provenance", {"params": params})
        logger.info("AGENT FINISH: clinical rows=%d", len(state.clinical_table))

        state.agent_status[agent].update({"finished_at": datetime.utcnow().isoformat(), "status": "finished"})
        state.messages.append({"role": "system", "content": "Clinical Trials Agent: analysis complete."})
    except Exception as e:
        state.agent_status[agent].update({"finished_at": datetime.utcnow().isoformat(), "status": "error", "error": str(e)})
        state.clinical_summary = f"Clinical Agent failed: {e}"
        state.clinical_table = []
        state.clinical_provenance = {"source": "clinical_agent", "error": str(e)}
        state.messages.append({"role": "system", "content": f"Clinical Agent error: {e}"})
    return state



from datetime import datetime
import json

def synthesizer_node(state: GraphState) -> GraphState:
    """
    Waits until all planned agents are finished/error (or timeout),
    then synthesizes a final EY-style consulting brief.
    """

    to_call = getattr(state, "to_call", []) or []
    if not to_call:
        return state

    statuses = state.agent_status or {}
    unfinished = [
        ag for ag in to_call
        if statuses.get(ag, {}).get("status") not in ("finished", "error")
    ]

    # timeout handling
    plan = getattr(state, "plan", {}) or {}
    timeout = plan.get("timeout_seconds", 30)
    plan_created = getattr(state, "plan_created_at", None)

    timed_out = False
    if plan_created:
        elapsed = (datetime.utcnow() - datetime.fromisoformat(plan_created)).total_seconds()
        if elapsed > timeout:
            timed_out = True

    if unfinished and not timed_out:
        return state  # wait until agents finish

    # -----------------------------
    # Build dynamic prompt
    # -----------------------------
    parts = []
    parts.append(
        "You are a senior EY pharma strategy consultant. "
        "Synthesize the following agent outputs into a single, coherent consulting-style brief. "
        "Do NOT invent insights for domains that are not present."
    )

    # Map agent → section intent
    section_map = {
        "iqvia": "MARKET INSIGHTS",
        "exim": "TRADE INSIGHTS",
        "patent": "PATENT & FTO",
        "clinical": "CLINICAL PIPELINE",
        "internal_docs": "INTERNAL DOCUMENT INSIGHTS",
    }

    sections_present = []

    for ag in to_call:
        summary = getattr(state, f"{ag}_summary", "")
        provenance = getattr(state, f"{ag}_provenance", {})
        table = getattr(state, f"{ag}_table", [])

        if not summary:
            continue

        sections_present.append(section_map.get(ag, ag.upper()))

        table_preview = (
            json.dumps(table[:3], default=str)
            if isinstance(table, list)
            else str(table)
        )

        parts.append(
            f"""
---
AGENT: {ag.upper()}
SECTION: {section_map.get(ag, ag.upper())}

PROVENANCE:
{json.dumps(provenance, indent=2, default=str)}

SUMMARY:
{summary}

TABLE PREVIEW (first rows):
{table_preview}
"""
        )

    # -----------------------------
    # Instruction block (dynamic!)
    # -----------------------------
    parts.append(
        f"""
Now write a professional consulting brief with the following rules:

1. Always include: EXECUTIVE SUMMARY
2. Include ONLY these sections if relevant:
   {", ".join(sections_present)}
3. Include: STRATEGIC RECOMMENDATIONS
4. Use plain text (no markdown, no bullets like **)
5. Be descriptive, reasoned, and action-oriented (EY style)
6. Reference data provenance implicitly (e.g., "based on IQVIA analysis")
7. Do NOT mention agents explicitly in the final output
"""
    )

    prompt = "\n".join(parts)

    # -----------------------------
    # Invoke LLM
    # -----------------------------
    resp = llm.invoke(prompt)
    state.final_answer = resp.content
    state.messages.append(
        {"role": "system", "content": "Synthesizer: final answer generated."}
    )

    return state



# --------------------------
# Routing helper for dispatcher
# --------------------------
def route_from_dispatcher(state: GraphState) -> str:
    """
    Decide which worker node the dispatcher should route to next.
    Returns the node name (one of the worker node ids) or 'synthesizer' when done.
    """
    to_call = getattr(state, "to_call", []) or []
    statuses = getattr(state, "agent_status", {}) or {}

    # pick the first agent that is still pending or not finished
    for ag in to_call:
        st = statuses.get(ag, {})
        if st.get("status") not in ("finished", "error", "running"):
            # return the node id for this agent
            if ag == "iqvia":
                return "iqvia_agent"
            if ag == "exim":
                return "exim_agent"
            if ag == "patent":
                return "patent_agent"
            if ag == "clinical":
                return "clinical_agent"
    # all finished or errored -> synthesizer
    return "synthesizer"


# --------------------------
# Build the graph
# --------------------------
def build_app():
    graph = StateGraph(GraphState)

    # nodes
    graph.add_node("planner", planner_node)
    graph.add_node("dispatcher", dispatcher_node)
    graph.add_node("iqvia_agent", iqvia_agent_node)
    graph.add_node("exim_agent", exim_agent_node)
    graph.add_node("patent_agent", patent_agent_node)
    graph.add_node("clinical_agent", clinical_agent_node)
    graph.add_node("synthesizer", synthesizer_node)

    # entry point
    graph.set_entry_point("planner")

    # linear edge: planner -> dispatcher
    graph.add_edge("planner", "dispatcher")

    # dispatcher conditional routing -> worker nodes or synthesizer
    graph.add_conditional_edges(
        "dispatcher",
        route_from_dispatcher,
        {
            "iqvia_agent": "iqvia_agent",
            "exim_agent": "exim_agent",
            "patent_agent": "patent_agent",
            "clinical_agent": "clinical_agent",
            "synthesizer": "synthesizer",
        },
    )

    # After each worker, return to dispatcher (so dispatcher decides next)
    graph.add_edge("iqvia_agent", "dispatcher")
    graph.add_edge("exim_agent", "dispatcher")
    graph.add_edge("patent_agent", "dispatcher")
    graph.add_edge("clinical_agent", "dispatcher")

    # final edges
    graph.add_edge("synthesizer", END)

    app = graph.compile()
    return app


# --------------------------
# Quick local test
# --------------------------
if __name__ == "__main__":
    app = build_app()

    query = "Which cardiovascular diseases in India show high patient burden but limited branded competition?"
    initial_state = GraphState(user_query=query)

    raw_state = app.invoke(initial_state)
    final_state = GraphState(**raw_state)

    print("\n===== FINAL SYNTHESIZED ANSWER =====\n")
    print(final_state.final_answer)

    # Generate PDF with collected tables (safe fallbacks)
    report_path = generate_pdf_report(
        final_answer=final_state.final_answer or "",
        iqvia_table=final_state.iqvia_table or [],
        exim_table=final_state.exim_table or [],
        patent_table=final_state.patent_table or [],
        clinical_table=final_state.clinical_table or [],
    )
    print(f"\nPDF report generated at: {report_path}")
