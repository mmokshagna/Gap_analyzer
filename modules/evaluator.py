"""LLM-based evaluator that scores a single SOC 2 control against retrieved context."""

import json
import re
from typing import List, TypedDict

from controls.soc2_controls import Control
from services.llm.base import LLMClient, LLMError

# ── Result schema ────────────────────────────────────────────────────────────


class ControlResult(TypedDict):
    control_id: str
    status: str           # "MET" | "PARTIAL" | "MISSING" | "EVALUATION_ERROR"
    confidence: float     # 0.0 – 1.0
    evidence: str         # direct quote / summary from policy
    gap_description: str  # what is missing; empty string when status == "MET"
    recommendation: str   # remediation action; empty string when status == "MET"
    error_message: str    # non-empty only when status == "EVALUATION_ERROR"


# ── Prompts ──────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are a senior SOC 2 Type II compliance auditor with deep expertise in the \
AICPA Trust Services Criteria. Your job is to evaluate whether a security policy \
document satisfies a specific SOC 2 control requirement.

You will receive:
1. A control ID, title, and description.
2. Excerpts from the policy document most relevant to that control.

Respond with ONLY a single valid JSON object — no markdown, no code fences, \
no explanation. Use exactly this schema:

{
  "status": "<MET | PARTIAL | MISSING>",
  "confidence": <number between 0.0 and 1.0>,
  "evidence": "<verbatim quote or brief summary from the policy that supports your verdict>",
  "gap_description": "<what is absent or insufficient; empty string if status is MET>",
  "recommendation": "<specific, actionable remediation step; empty string if status is MET>"
}

Status definitions:
- MET      : The policy clearly and adequately addresses ALL aspects of the control.
- PARTIAL  : The policy addresses some aspects of the control but has meaningful gaps.
- MISSING  : The policy does not address this control at all, or mentions it only superficially.

Be conservative: prefer PARTIAL over MET when in doubt.\
"""

_USER_TEMPLATE = """\
Control ID:          {control_id}
Control Title:       {control_title}
Control Description: {control_description}

--- POLICY EXCERPTS ---
{context}
--- END EXCERPTS ---

Evaluate whether the policy excerpts satisfy this control and respond with \
the JSON object only.\
"""


# ── Helpers ──────────────────────────────────────────────────────────────────


def _extract_json(raw: str) -> dict:
    """Strip optional markdown fences and parse the first JSON object found."""
    # Remove ```json ... ``` or ``` ... ``` wrappers
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))

    # Try parsing the whole response
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Fallback: extract the first {...} block from mixed-text responses
    obj = re.search(r"\{.*\}", raw, re.DOTALL)
    if obj:
        return json.loads(obj.group(0))

    raise json.JSONDecodeError("No JSON object found in response", raw, 0)


def _error_result(control_id: str, message: str) -> ControlResult:
    """Return a sentinel result indicating the LLM call failed for this control."""
    return ControlResult(
        control_id=control_id,
        status="EVALUATION_ERROR",
        confidence=0.0,
        evidence="",
        gap_description="",
        recommendation="",
        error_message=message[:200],   # cap length for UI display
    )


def _build_context(chunks: List[str]) -> str:
    if not chunks:
        return "No relevant policy content was found for this control."
    return "\n\n---\n\n".join(chunks)


# ── Public API ───────────────────────────────────────────────────────────────


def evaluate_control(
    control: Control,
    context_chunks: List[str],
    llm_client: LLMClient,
) -> ControlResult:
    """
    Call the LLM to evaluate one SOC 2 control against retrieved policy chunks.

    Args:
        control:        The SOC 2 control to evaluate.
        context_chunks: Top-k chunks retrieved from the policy document.
        llm_client:     An initialised :class:`~services.llm.base.LLMClient`.

    Returns:
        A :class:`ControlResult` TypedDict. On any API or parse failure the
        result has ``status="EVALUATION_ERROR"`` instead of raising.
    """
    try:
        user_message = _USER_TEMPLATE.format(
            control_id=control.id,
            control_title=control.title,
            control_description=control.description,
            context=_build_context(context_chunks),
        )

        raw: str = llm_client.generate(prompt=user_message, system=_SYSTEM_PROMPT)

        try:
            parsed = _extract_json(raw)
        except json.JSONDecodeError:
            return _error_result(control.id, f"Unparseable LLM response: {raw[:120]}")

        status = parsed.get("status", "").upper()
        if status not in {"MET", "PARTIAL", "MISSING"}:
            return _error_result(
                control.id,
                f"Invalid status value returned by LLM: '{status}'",
            )

        return ControlResult(
            control_id=control.id,
            status=status,
            confidence=float(parsed.get("confidence", 0.0)),
            evidence=str(parsed.get("evidence", "")),
            gap_description=str(parsed.get("gap_description", "")),
            recommendation=str(parsed.get("recommendation", "")),
            error_message="",
        )

    except LLMError as exc:
        return _error_result(control.id, str(exc))
    except Exception as exc:
        return _error_result(control.id, f"Unexpected error: {exc}")
