"""Deterministic array-level wash decision engine and PKR economics estimator."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from solarwash.schemas import ArrayAuditResult, PanelDecision, PanelInference

DEFAULT_ECONOMICS: dict[str, float] = {
    "array_kw": 10.0,
    "tariff_pkr_per_kwh": 60.0,
    "wash_cost_pkr": 2000.0,
    "peak_sun_hours": 4.5,
    "soiling_loss_pct": 15.0,
}


def classify_panel(p_dust: float, threshold: float) -> tuple[bool, str, str]:
    """Return (needs_wash, severity, action) for a panel probability and threshold."""
    prob = max(0.0, min(1.0, float(p_dust)))
    tau = max(0.01, min(0.99, float(threshold)))
    needs_wash = prob >= tau

    if prob >= max(0.80, tau):
        severity = "HEAVY_DUST"
    elif needs_wash:
        severity = "MODERATE_DUST"
    elif prob >= max(0.0, tau - 0.10):
        severity = "BORDERLINE"
    else:
        severity = "CLEAN"

    if needs_wash:
        action = "Wash Panel"
    elif severity == "BORDERLINE":
        action = "Inspect / Monitor"
    else:
        action = "No Action"

    return needs_wash, severity, action


def compute_economics(
    dusty_ratio: float,
    economics_cfg: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Compute rule-of-thumb daily kWh loss, PKR loss, and wash payback days."""
    if economics_cfg is None:
        return None

    array_kw = max(0.0, float(economics_cfg.get("array_kw", DEFAULT_ECONOMICS["array_kw"])))
    tariff = max(
        0.0, float(economics_cfg.get("tariff_pkr_per_kwh", DEFAULT_ECONOMICS["tariff_pkr_per_kwh"]))
    )
    wash_cost = max(
        0.0, float(economics_cfg.get("wash_cost_pkr", DEFAULT_ECONOMICS["wash_cost_pkr"]))
    )
    sun_hours = max(
        0.0, float(economics_cfg.get("peak_sun_hours", DEFAULT_ECONOMICS["peak_sun_hours"]))
    )
    loss_pct = max(
        0.0,
        min(
            100.0,
            float(economics_cfg.get("soiling_loss_pct", DEFAULT_ECONOMICS["soiling_loss_pct"])),
        ),
    )
    ratio = max(0.0, min(1.0, float(dusty_ratio)))

    daily_gen_kwh = array_kw * sun_hours
    est_daily_loss_kwh = daily_gen_kwh * (loss_pct / 100.0) * ratio
    est_daily_loss_pkr = est_daily_loss_kwh * tariff
    est_monthly_loss_pkr = est_daily_loss_pkr * 30.0

    if est_daily_loss_pkr > 0.0:
        payback_days: float | None = wash_cost / est_daily_loss_pkr if wash_cost > 0.0 else 0.0
    else:
        payback_days = None

    return {
        "array_kw": array_kw,
        "tariff_pkr_per_kwh": tariff,
        "wash_cost_pkr": wash_cost,
        "peak_sun_hours": sun_hours,
        "soiling_loss_pct": loss_pct,
        "est_daily_loss_kwh": round(est_daily_loss_kwh, 2),
        "est_daily_loss_pkr": round(est_daily_loss_pkr, 2),
        "est_monthly_loss_pkr": round(est_monthly_loss_pkr, 2),
        "payback_days": round(payback_days, 1) if payback_days is not None else None,
        "disclaimer": (
            "Engineering rule-of-thumb estimate based on user-entered array kW, "
            "peak sun hours, and assumed soiling loss; actual yield depends on "
            "irradiance and inverter limits."
        ),
    }


def evaluate_array(
    inferences: Sequence[PanelInference],
    threshold: float,
    batch_hash: str = "",
    economics_cfg: dict[str, Any] | None = None,
) -> ArrayAuditResult:
    """Evaluate cached panel probabilities at a given sensitivity threshold."""
    tau = max(0.01, min(0.99, float(threshold)))
    decisions: list[PanelDecision] = []

    for inf in inferences:
        needs_wash, severity, action = classify_panel(inf.p_dust, tau)
        decisions.append(
            PanelDecision(
                panel_id=inf.panel_id,
                filename=inf.filename,
                p_dust=round(float(inf.p_dust), 4),
                needs_wash=needs_wash,
                severity=severity,
                action=action,
            )
        )

    total = len(decisions)
    wash_count = sum(1 for d in decisions if d.needs_wash)
    clean_count = total - wash_count
    dusty_ratio = (wash_count / total) if total > 0 else 0.0
    avg_prob = (sum(inf.p_dust for inf in inferences) / total) if total > 0 else 0.0

    if total == 0:
        verdict = "WAIT"
        summary = "No panels provided for inspection."
    elif dusty_ratio >= 0.40:
        verdict = "WASH_NOW"
        summary = (
            f"Wash recommended now: {wash_count}/{total} panels ({dusty_ratio:.0%}) "
            f"exceed threshold {tau:.2f}."
        )
    elif wash_count > 0:
        verdict = "SPOT_CLEAN"
        summary = (
            f"Spot-clean flagged panels: {wash_count}/{total} panels ({dusty_ratio:.0%}) "
            f"need washing; full-array wash can wait to save water."
        )
    else:
        verdict = "WAIT"
        summary = (
            f"No wash needed — save water. All {total} inspected panels are below "
            f"threshold {tau:.2f}."
        )

    economics = compute_economics(dusty_ratio=dusty_ratio, economics_cfg=economics_cfg)

    return ArrayAuditResult(
        batch_hash=batch_hash,
        total_panels=total,
        wash_count=wash_count,
        clean_count=clean_count,
        dusty_ratio=round(dusty_ratio, 4),
        avg_soiling_prob=round(avg_prob, 4),
        threshold_used=round(tau, 4),
        array_verdict=verdict,
        verdict_summary=summary,
        panel_decisions=decisions,
        economics=economics,
    )
