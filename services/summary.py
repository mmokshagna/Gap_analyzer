"""
services/summary.py

Build a prompt and call the LLM to generate a professional executive summary
of a SOC 2 gap analysis.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, TypedDict

import anthropic


# ── Return type ───────────────────────────────────────────────────────────────


class ExecutiveSummary(TypedDict):
    executive_summary: str                  # one paragraph, audit-style prose
    readiness_rating: str                   # "Poor" | "Moderate" | "Strong"
    top_3_recommendations: List[str]        # exactly 3 action items


# ── System prompt (static) ────────────────────────────────────────────────────

_SYSTEM = """\
You are a Big-4 SOC 2 audit partner writing a one-page executive briefing for \
a CISO and their board. Your tone is direct, professional, and free of \
marketing language. You cite numbers, not generalities.

YOUR ONLY OUTPUT must be a single valid JSON object with no markdown fences, \
no preamble, and no trailing commentary.

REQUIRED SCHEMA:
{
  "executive_summary":       string  — exactly ONE paragraph (4–6 sentences).
                                       Must state the overall score, readiness rating,
                                       the most critical gaps, and the audit risk if
                                       gaps are not addressed. No bullet points inside.
  "readiness_rating":        string  — exactly one of: "Poor" | "Moderate" | "Strong"
                                       Poor     : score < 50 % or any Critical-path control Not Covered
                                       Moderate : 50 %–79 % with remediable gaps
                                       Strong   : ≥ 80 % with only minor gaps remaining
  "top_3_recommendations":   array   — exactly 3 strings.
                                       Each is a single, imperative action sentence
                                       (≤ 25 words). Prioritise the highest-risk gaps.
                                       Do not number them; the array index is the rank.
}

RULES:
1. Base every statement strictly on the data provided — no invented controls or scores.
2. executive_summary must include the numeric score percentage.
3. Each recommendation must name the specific control ID it addresses.
4. If all controls are Covered, state that the organisation is audit-ready and
   recommend maintaining the current posture with annual review.\
"""


# ── Prompt builder ────────────────────────────────────────────────────────────

_CONTROL_ROW = "  {control_id:<8} {status:<20} {risk_level}"

_NO_GAPS_MSG = "  (none — all High-risk controls are Covered)"


def build_executive_summary_prompt(
    score_report: Dict[str, Any],
    top_high_risk_gaps: List[Dict[str, Any]],
    results: List[Dict[str, Any]],
) -> str:
    """
    Build the user-side prompt for the executive summary LLM call.

    Parameters
    ----------
    score_report:
        ``ScoreSummary`` dict from ``services.scoring.compute_score``.
    top_high_risk_gaps:
        Filtered High-risk gap list (already sliced to ≤ 5 items by the scorer).
    results:
        Full list of per-control evaluation dicts (all controls, all statuses).

    Returns
    -------
    str
        Formatted user prompt ready to pass as the ``content`` of a
        ``{"role": "user", ...}`` message.
    """
    score_pct: float = score_report.get("score_percentage", 0.0)
    counts: Dict[str, int] = score_report.get(
        "counts", {"Covered": 0, "Partially Covered": 0, "Not Covered": 0}
    )
    total = len(results)

    # ── Score block ───────────────────────────────────────────────────────────
    score_block = (
        f"Overall compliance score : {score_pct:.1f}%\n"
        f"Total controls evaluated : {total}\n"
        f"  Covered                : {counts.get('Covered', 0)}\n"
        f"  Partially Covered      : {counts.get('Partially Covered', 0)}\n"
        f"  Not Covered            : {counts.get('Not Covered', 0)}"
    )

    # ── High-risk gaps block ──────────────────────────────────────────────────
    if top_high_risk_gaps:
        gap_rows = "\n".join(
            _CONTROL_ROW.format(
                control_id=g.get("control_id", "N/A"),
                status=g.get("status", "N/A"),
                risk_level=g.get("risk_level", "N/A"),
            )
            for g in top_high_risk_gaps
        )
        gap_block = f"  {'Control':<8} {'Status':<20} Risk\n{gap_rows}"
    else:
        gap_block = _NO_GAPS_MSG

    # ── Full control breakdown ────────────────────────────────────────────────
    breakdown_rows = "\n".join(
        _CONTROL_ROW.format(
            control_id=r.get("control_id", "N/A"),
            status=r.get("status", "N/A"),
            risk_level=r.get("risk_level", "N/A"),
        )
        for r in results
    )
    breakdown_block = (
        f"  {'Control':<8} {'Status':<20} Risk\n{breakdown_rows}"
        if results
        else "  (no results)"
    )

    return (
        "=== SOC 2 GAP ANALYSIS — EXECUTIVE BRIEFING DATA ===\n\n"
        "SCORE SUMMARY\n"
        f"{score_block}\n\n"
        "HIGH-RISK GAPS (priority remediation required)\n"
        f"{gap_block}\n\n"
        "FULL CONTROL BREAKDOWN\n"
        f"{breakdown_block}\n\n"
        "=== END OF DATA ===\n\n"
        "Generate the executive briefing JSON object now."
    )


# ── LLM caller ────────────────────────────────────────────────────────────────

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_VALID_RATINGS = {"Poor", "Moderate", "Strong"}


def _parse_response(raw: str) -> ExecutiveSummary:
    """Extract and validate the JSON object from the LLM response."""
    fenced = _FENCE_RE.search(raw)
    parsed: Dict[str, Any] = json.loads(fenced.group(1) if fenced else raw)

    rating: str = parsed.get("readiness_rating", "")
    if rating not in _VALID_RATINGS:
        raise ValueError(
            f"Invalid readiness_rating '{rating}'. Expected one of {_VALID_RATINGS}."
        )

    recs: List[str] = parsed.get("top_3_recommendations", [])
    if not isinstance(recs, list) or len(recs) != 3:
        raise ValueError(
            f"top_3_recommendations must be a list of exactly 3 strings, got: {recs!r}"
        )

    return ExecutiveSummary(
        executive_summary=str(parsed.get("executive_summary", "")),
        readiness_rating=rating,
        top_3_recommendations=[str(r) for r in recs],
    )


def generate_executive_summary(
    client: anthropic.Anthropic,
    score_report: Dict[str, Any],
    top_high_risk_gaps: List[Dict[str, Any]],
    results: List[Dict[str, Any]],
    model: str = "claude-sonnet-4-6",
) -> ExecutiveSummary:
    """
    Call the LLM to produce an audit-style executive summary.

    Parameters
    ----------
    client:
        Initialised ``anthropic.Anthropic`` client.
    score_report:
        ``ScoreSummary`` from ``services.scoring.compute_score``.
    top_high_risk_gaps:
        High-risk gap list from the same summary (≤ 5 items).
    results:
        Full per-control evaluation list.
    model:
        Claude model ID.

    Returns
    -------
    ExecutiveSummary
        Validated dict with ``executive_summary``, ``readiness_rating``,
        and ``top_3_recommendations``.

    Raises
    ------
    ValueError
        If the LLM returns malformed JSON or an invalid rating value.
    """
    user_prompt = build_executive_summary_prompt(
        score_report, top_high_risk_gaps, results
    )

    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=_SYSTEM,
        messages=[{"role": "user", "content": user_prompt}],
    )

    raw: str = response.content[0].text.strip()

    try:
        return _parse_response(raw)
    except (json.JSONDecodeError, KeyError) as exc:
        raise ValueError(
            f"LLM returned an unparseable executive summary.\n"
            f"Raw response:\n{raw}"
        ) from exc
