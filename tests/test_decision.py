"""Unit tests for solarwash.decision."""

from __future__ import annotations

from solarwash.decision import DEFAULT_ECONOMICS, classify_panel, compute_economics, evaluate_array
from solarwash.schemas import PanelInference


def _inf(idx: int, prob: float) -> PanelInference:
    return PanelInference(
        panel_id=f"Panel-{idx:02d} (p{idx}.jpg)",
        filename=f"p{idx}.jpg",
        width=640,
        height=480,
        p_dust=prob,
        inference_ms=12.5,
        thumbnail_bytes=b"",
    )


def test_classify_panel_tiers() -> None:
    assert classify_panel(0.90, 0.50) == (True, "HEAVY_DUST", "Wash Panel")
    assert classify_panel(0.60, 0.50) == (True, "MODERATE_DUST", "Wash Panel")
    assert classify_panel(0.45, 0.50) == (False, "BORDERLINE", "Inspect / Monitor")
    assert classify_panel(0.15, 0.50) == (False, "CLEAN", "No Action")


def test_evaluate_array_verdicts_and_threshold_re_eval() -> None:
    # Single dusty panel -> WASH_NOW
    single_dusty = evaluate_array([_inf(1, 0.85)], threshold=0.50, batch_hash="abc")
    assert single_dusty.array_verdict == "WASH_NOW"
    assert single_dusty.wash_count == 1

    # Single clean panel -> WAIT
    single_clean = evaluate_array([_inf(1, 0.15)], threshold=0.50, batch_hash="abc")
    assert single_clean.array_verdict == "WAIT"
    assert single_clean.wash_count == 0

    # 1 of 5 dusty (20% < 40%) -> SPOT_CLEAN
    batch = [_inf(1, 0.72), _inf(2, 0.25), _inf(3, 0.20), _inf(4, 0.15), _inf(5, 0.10)]
    spot = evaluate_array(batch, threshold=0.50, batch_hash="h1")
    assert spot.array_verdict == "SPOT_CLEAN"
    assert spot.wash_count == 1

    # Raise threshold to 0.80 -> WAIT without changing raw inferences
    wait = evaluate_array(batch, threshold=0.80, batch_hash="h1")
    assert wait.array_verdict == "WAIT"
    assert wait.wash_count == 0

    # Lower threshold to 0.18 -> 3/5 = 60% >= 40% -> WASH_NOW
    wash = evaluate_array(batch, threshold=0.18, batch_hash="h1")
    assert wash.array_verdict == "WASH_NOW"
    assert wash.wash_count == 3

    # Empty batch
    empty = evaluate_array([], threshold=0.50)
    assert empty.array_verdict == "WAIT"
    assert empty.total_panels == 0


def test_compute_economics_and_edge_cases() -> None:
    econ = compute_economics(dusty_ratio=1.0, economics_cfg=DEFAULT_ECONOMICS)
    assert econ is not None
    # 10 kW * 4.5 h * 0.15 * 1.0 = 6.75 kWh/day; * 60 PKR = 405 PKR/day; 2000/405 = 4.9 days
    assert econ["est_daily_loss_kwh"] == 6.75
    assert econ["est_daily_loss_pkr"] == 405.0
    assert econ["payback_days"] == 4.9
    assert "Engineering rule-of-thumb" in econ["disclaimer"]

    # Zero dusty ratio -> payback_days is None
    zero_dust = compute_economics(dusty_ratio=0.0, economics_cfg=DEFAULT_ECONOMICS)
    assert zero_dust is not None
    assert zero_dust["est_daily_loss_pkr"] == 0.0
    assert zero_dust["payback_days"] is None

    # Zero tariff or zero array_kw -> payback_days is None
    zero_kw = compute_economics(
        dusty_ratio=0.5,
        economics_cfg={"array_kw": 0.0, "tariff_pkr_per_kwh": 60.0, "wash_cost_pkr": 2000.0},
    )
    assert zero_kw is not None and zero_kw["payback_days"] is None

    # Zero wash cost with positive loss -> 0.0 days
    free_wash = compute_economics(
        dusty_ratio=0.5,
        economics_cfg={"array_kw": 10.0, "tariff_pkr_per_kwh": 60.0, "wash_cost_pkr": 0.0},
    )
    assert free_wash is not None and free_wash["payback_days"] == 0.0
