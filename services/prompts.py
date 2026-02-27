"""
services/prompts.py

Prompt builder for SOC 2 control evaluation.
Returns a (system_prompt, user_prompt) pair ready for the Claude messages API.
"""

from __future__ import annotations

from typing import List, NamedTuple


# ── Return type ───────────────────────────────────────────────────────────────


class PromptPair(NamedTuple):
    system: str   # passed to client.messages.create(system=...)
    user: str     # passed as messages=[{"role": "user", "content": ...}]


# ── System prompt (static) ────────────────────────────────────────────────────

_SYSTEM = """\
You are a senior SOC 2 Type II compliance auditor specialising in the AICPA \
Trust Services Criteria. You are rigorous, evidence-driven, and conservative: \
you never infer controls that are not explicitly stated in the policy text.

YOUR ONLY OUTPUT must be a single, valid JSON object. No markdown fences, no \
prose before or after, no explanation. Any deviation makes the response unusable.

OUTPUT SCHEMA (all fields required):
{
  "control_id":      string   — copied verbatim from the input,
  "status":          string   — exactly one of: "Covered" | "Partially Covered" | "Not Covered",
  "evidence_quote":  string   — a VERBATIM copy-paste from the provided chunks
                               (not a paraphrase); empty string "" if no evidence exists,
  "missing_elements": array   — required_elements that are NOT evidenced in the chunks;
                               empty array [] when status is "Covered",
  "risk_level":      string   — exactly one of: "Low" | "Medium" | "High",
  "confidence":      number   — float in [0.0, 1.0] reflecting certainty in your verdict
}

STATUS RULES (apply in order — stop at the first that matches):
1. "Not Covered"      — the chunks contain NO relevant policy language for this control,
                        OR the control is mentioned only in passing with no actionable detail.
2. "Partially Covered" — at least one required_element is evidenced but one or more are absent.
3. "Covered"          — every required_element is clearly and explicitly addressed in the chunks.
   CAUTION: default to "Partially Covered" over "Covered" when any doubt exists.

EVIDENCE RULES:
- evidence_quote MUST be a continuous verbatim extract from the chunk text.
- Maximum 2–3 sentences. If multiple chunks contain evidence, use the strongest single quote.
- If status is "Not Covered", evidence_quote MUST be "" (empty string).
- Do NOT synthesise, paraphrase, or combine text from different locations.

MISSING ELEMENTS RULES:
- List only items from required_elements that are absent or insufficiently addressed.
- Use the exact wording from required_elements, not your own phrasing.
- If status is "Covered", missing_elements MUST be [].

RISK LEVEL HEURISTIC:
- "High"   — control is "Not Covered" OR ≥ 50 % of required_elements are missing.
- "Medium" — control is "Partially Covered" with < 50 % of required_elements missing.
- "Low"    — control is "Covered" (all elements present).
  Escalate one level when the control governs authentication, encryption, or incident response.\
"""


# ── User prompt template ──────────────────────────────────────────────────────

_USER_TEMPLATE = """\
============================
CONTROL UNDER EVALUATION
============================
Control ID   : {control_id}
Title        : {title}
Description  : {description}

Required Elements (you must check each one):
{numbered_elements}

============================
POLICY DOCUMENT EXCERPTS
(These are the ONLY source of evidence you may use.)
============================
{chunks_block}
============================
END OF EXCERPTS
============================

Task: Evaluate whether the excerpts satisfy each required element for control \
{control_id}. Respond with the JSON object only.\
"""

_CHUNK_SEPARATOR = "\n\n[EXCERPT {n}]\n"
_NO_CHUNKS_MSG = (
    "[NO EXCERPTS RETRIEVED — no relevant policy text was found for this control. "
    "Status must be \"Not Covered\" and evidence_quote must be \"\".]\n"
)


# ── Builder ───────────────────────────────────────────────────────────────────


def build_control_eval_prompt(
    control_id: str,
    title: str,
    description: str,
    required_elements: List[str],
    retrieved_chunks: List[str],
) -> PromptPair:
    """
    Build a (system, user) prompt pair for evaluating one SOC 2 control.

    Parameters
    ----------
    control_id:
        SOC 2 control identifier, e.g. ``"CC6.1"``.
    title:
        Short human-readable control title.
    description:
        One-to-two sentence description of what the control requires.
    required_elements:
        Ordered list of specific policy elements the auditor must check.
        Each item maps directly to an LLM checklist item and appears verbatim
        in ``missing_elements`` if absent.
    retrieved_chunks:
        Top-k text chunks retrieved from the policy document. Pass an empty
        list when the retriever found nothing — the system prompt instructs
        the model to return "Not Covered" in that case.

    Returns
    -------
    PromptPair
        A named tuple with ``.system`` and ``.user`` attributes, ready for::

            client.messages.create(
                system=pair.system,
                messages=[{"role": "user", "content": pair.user}],
            )
    """
    # Number each required element for clarity in the model's checklist.
    numbered_elements = "\n".join(
        f"  {i}. {element}"
        for i, element in enumerate(required_elements, start=1)
    )

    # Build the excerpts block; be explicit when nothing was retrieved.
    if retrieved_chunks:
        chunks_block = "".join(
            _CHUNK_SEPARATOR.format(n=i) + chunk.strip()
            for i, chunk in enumerate(retrieved_chunks, start=1)
        ).lstrip("\n")
    else:
        chunks_block = _NO_CHUNKS_MSG

    user = _USER_TEMPLATE.format(
        control_id=control_id,
        title=title,
        description=description,
        numbered_elements=numbered_elements,
        chunks_block=chunks_block,
    )

    return PromptPair(system=_SYSTEM, user=user)
