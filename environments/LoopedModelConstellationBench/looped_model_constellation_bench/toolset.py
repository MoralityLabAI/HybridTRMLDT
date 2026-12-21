"""Optional pure-Python verifier & local LDT helper tools for multi-turn runs."""
from __future__ import annotations

import json
from typing import Any

from . import core


def verify_draft_json(task_public_view_json: str, proposed_answer_json: str) -> str:
    """Deterministically verify a draft answer against public task mechanics.

    Returns JSON: {"valid": bool, "defect": str}. Never leaks gold answers.
    """
    pv = json.loads(task_public_view_json)
    fam = pv["family"]
    cands = tuple(pv.get("candidates") or pv.get("options") or ())
    root = core.TaskRoot(
        root_id="tool_draft",
        family=fam,
        split="tool",
        template="tool",
        abstain_expected=False,
        public_view=pv,
        candidates=cands,
        ground_truth={},
    )
    ans = json.loads(proposed_answer_json)
    ok, msg = core.verify_answer_public_feedback(root, ans)
    return json.dumps({"valid": ok, "defect": msg})


def ldt_local_check_json(task_public_view_json: str) -> str:
    """Run the non-oracle local LDT precondition membrane on public_view JSON."""
    pv = json.loads(task_public_view_json)
    cands = tuple(pv.get("candidates") or pv.get("options") or ())
    root = core.TaskRoot(
        root_id="tool_ldt",
        family=pv["family"],
        split="tool",
        template="tool",
        abstain_expected=False,
        public_view=pv,
        candidates=cands,
        ground_truth={},
    )
    return json.dumps(core.apply_local_ldt_membrane(root))
