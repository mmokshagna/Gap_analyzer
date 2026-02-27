"""
services/scoring.py

Aggregate per-control evaluation results into a compliance score summary.
"""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict


# ── Types ─────────────────────────────────────────────────────────────────────


# TypedDict functional form required for keys that contain spaces.
StatusCounts = TypedDict(
    "StatusCounts",
    {"Covered": int, "Partially Covered": int, "Not Covered": int},
)


class ScoreSummary(TypedDict):
    score_percentage: float
    counts: StatusCounts
    top_high_risk_gaps: List[Dict[str, Any]]


# ── Constants ─────────────────────────────────────────────────────────────────

_WEIGHTS: Dict[str, float] = {
    "Covered":           1.0,
    "Partially Covered": 0.5,
    "Not Covered":       0.0,
}

_ZERO_COUNTS: StatusCounts = {"Covered": 0, "Partially Covered": 0, "Not Covered": 0}

_TOP_GAPS_LIMIT = 5


# ── Public API ────────────────────────────────────────────────────────────────


def compute_score(results: List[Dict[str, Any]]) -> ScoreSummary:
    """
    Aggregate per-control evaluation dicts into a compliance score summary.

    Parameters
    ----------
    results:
        List of control evaluation dicts. Each dict must contain at minimum:
        - ``"status"``     : ``"Covered" | "Partially Covered" | "Not Covered"``
        - ``"risk_level"`` : ``"Low" | "Medium" | "High"``
        Any extra keys (``control_id``, ``evidence_quote``, etc.) are passed
        through unchanged in ``top_high_risk_gaps``.

    Returns
    -------
    ScoreSummary
        ``score_percentage``  — weighted mean expressed as 0–100 (2 d.p.).
        ``counts``            — absolute count per status value.
        ``top_high_risk_gaps``— up to 5 High-risk controls that are not "Covered",
                                ordered by severity (Not Covered before Partially Covered).

    Notes
    -----
    - Unknown status values contribute a weight of 0.0 and are counted under
      whichever bucket their string matches, falling back to "Not Covered".
    - An empty ``results`` list returns a zero-score summary with no gaps.
    """
    if not results:
        return ScoreSummary(
            score_percentage=0.0,
            counts={"Covered": 0, "Partially Covered": 0, "Not Covered": 0},
            top_high_risk_gaps=[],
        )

    counts: Dict[str, int] = {"Covered": 0, "Partially Covered": 0, "Not Covered": 0}
    weighted_sum = 0.0

    for result in results:
        status: str = result.get("status", "Not Covered")
        weight = _WEIGHTS.get(status, 0.0)
        weighted_sum += weight

        if status in counts:
            counts[status] += 1
        else:
            counts["Not Covered"] += 1

    score = round((weighted_sum / len(results)) * 100, 2)

    # High-risk gaps: risk_level == "High" and not fully covered.
    # Order: "Not Covered" before "Partially Covered" (worst first).
    _gap_order = {"Not Covered": 0, "Partially Covered": 1}

    high_risk_gaps = [
        r for r in results
        if r.get("risk_level") == "High" and r.get("status") != "Covered"
    ]
    high_risk_gaps.sort(key=lambda r: _gap_order.get(r.get("status", ""), 2))

    return ScoreSummary(
        score_percentage=score,
        counts={
            "Covered":           counts["Covered"],
            "Partially Covered": counts["Partially Covered"],
            "Not Covered":       counts["Not Covered"],
        },
        top_high_risk_gaps=high_risk_gaps[:_TOP_GAPS_LIMIT],
    )
