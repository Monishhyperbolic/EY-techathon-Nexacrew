# src/graph_state.py
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field

@dataclass
class GraphState:
    # user input + chat messages
    user_query: str = ""
    messages: List[Dict[str, Any]] = field(default_factory=list)

    # Planner / Dispatcher
    plan: Optional[Dict[str, Any]] = None
    plan_created_at: Optional[str] = None
    to_call: List[str] = field(default_factory=list)                        # list of agent names to run
    step_params: Dict[str, Dict[str, Any]] = field(default_factory=dict)    # params per agent
    agent_status: Dict[str, Dict[str, Any]] = field(default_factory=dict)   # runtime status per agent

    # Agent outputs + provenance
    iqvia_summary: Optional[str] = None
    iqvia_table: List[Dict[str, Any]] = field(default_factory=list)
    iqvia_provenance: Dict[str, Any] = field(default_factory=dict)

    exim_summary: Optional[str] = None
    exim_table: List[Dict[str, Any]] = field(default_factory=list)
    exim_provenance: Dict[str, Any] = field(default_factory=dict)

    patent_summary: Optional[str] = None
    patent_table: List[Dict[str, Any]] = field(default_factory=list)
    patent_provenance: Dict[str, Any] = field(default_factory=dict)

    clinical_summary: Optional[str] = None
    clinical_table: List[Dict[str, Any]] = field(default_factory=list)
    clinical_provenance: Dict[str, Any] = field(default_factory=dict)

    # Optional internal docs / other agents (add later if needed)
    # internal_summary: Optional[str] = None
    # internal_table: List[Dict[str, Any]] = field(default_factory=list)
    # internal_provenance: Dict[str, Any] = field(default_factory=dict)

    # Final synthesized answer
    final_answer: Optional[str] = None
