"""Automated Solar Wash — Dirty Solar Panel Detect Streamlit Web Application."""

from __future__ import annotations

import hashlib
import html
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from solarwash.decision import DEFAULT_ECONOMICS, evaluate_array
from solarwash.heatmap import generate_dust_heatmap
from solarwash.inference import SolarWashDetector
from solarwash.io_utils import load_uploads
from solarwash.pipeline import analyze_batch
from solarwash.report import build_csv_bytes, build_pdf_bytes
from solarwash.schemas import ArrayAuditResult, LoadedImage, PanelInference

DEMO_DIR = Path(__file__).resolve().parent / "assets" / "demo_rooftop"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


class _PreviewMockDetector:
    """Deterministic lightweight mock detector for local UI preview before weights exist."""

    arch = "ui_preview_mock (no weights loaded)"
    backend = "mock_preview"
    default_threshold = 0.50

    def predict_proba(self, img: Image.Image) -> float:
        return self.predict_batch([img])[0]

    def predict_batch(self, imgs: list[Image.Image]) -> list[float]:
        scores: list[float] = []
        for im in imgs:
            arr = np.asarray(im.resize((64, 64)), dtype=np.float32) / 255.0
            warmth = float(np.mean(np.maximum(0.0, arr[..., 0] - arr[..., 2])))
            scores.append(float(np.clip(0.18 + warmth * 2.2, 0.05, 0.96)))
        return scores


@st.cache_resource(show_spinner="Loading SolarWash model...")
def load_detector() -> tuple[SolarWashDetector | None, str | None]:
    """Load the production ONNX/classical detector once per container."""
    try:
        return SolarWashDetector.from_hub_or_local(), None
    except Exception as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False)
def _load_demo_thumbnails(paths: tuple[str, ...]) -> list[tuple[str, bytes]]:
    """Load lightweight JPEG thumbnails for the repository test assets gallery."""
    thumbs: list[tuple[str, bytes]] = []
    for path_str in paths:
        path = Path(path_str)
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((320, 240))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=82)
        thumbs.append((path.name, buf.getvalue()))
    return thumbs


def _generate_synthetic_preview_items() -> list[tuple[str, bytes]]:
    items: list[tuple[str, bytes]] = []
    specs = [
        ("preview_clean_01.jpg", (22, 58, 155), False),
        ("preview_clean_02.jpg", (28, 65, 165), False),
        ("preview_dusty_01.jpg", (175, 138, 86), True),
        ("preview_dusty_02.jpg", (188, 148, 92), True),
    ]
    for name, color, dusty in specs:
        img = Image.new("RGB", (320, 240), color=color)
        draw = ImageDraw.Draw(img)
        for x in range(0, 320, 40):
            draw.line([(x, 0), (x, 240)], fill=(200, 210, 225), width=2)
        for y in range(0, 240, 40):
            draw.line([(0, y), (320, y)], fill=(200, 210, 225), width=2)
        if dusty:
            draw.rectangle([30, 30, 260, 190], fill=(192, 150, 88))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        items.append((name, buf.getvalue()))
    return items


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 12px;
            border-color: rgba(148, 163, 184, 0.16);
        }
        .sw-header {
            margin-bottom: 0.9rem;
        }
        .sw-title {
            font-size: 2.15rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            margin: 0;
            line-height: 1.15;
        }
        .sw-subtitle {
            font-size: 1.02rem;
            font-weight: 500;
            color: #F59E0B;
            margin: 0.25rem 0 0 0;
            letter-spacing: 0.01em;
        }
        .sw-desc {
            font-size: 0.92rem;
            color: #94A3B8;
            margin: 0.45rem 0 0 0;
            max-width: 780px;
            line-height: 1.5;
        }
        .sw-verdict {
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
            border: 1px solid rgba(148, 163, 184, 0.16);
        }
        .sw-verdict-wash {
            border-left: 4px solid #EF4444;
            background: rgba(239, 68, 68, 0.12);
        }
        .sw-verdict-spot {
            border-left: 4px solid #F59E0B;
            background: rgba(245, 158, 11, 0.12);
        }
        .sw-verdict-clean {
            border-left: 4px solid #10B981;
            background: rgba(16, 185, 129, 0.12);
        }
        .sw-verdict-title {
            font-size: 1rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0 0 0.25rem 0;
        }
        .sw-verdict-summary {
            font-size: 0.92rem;
            color: #CBD5E1;
            margin: 0;
        }
        .sw-roi-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.75rem;
        }
        .sw-roi-tile {
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
        .sw-roi-label {
            font-size: 0.78rem;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .sw-roi-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.2;
        }
        .sw-roi-highlight {
            color: #FBBF24;
        }
        .sw-roi-callout {
            margin-top: 0.75rem;
            padding: 0.65rem 0.9rem;
            border-radius: 8px;
            background: rgba(245, 158, 11, 0.1);
            border: 1px solid rgba(245, 158, 11, 0.28);
            color: #FDE68A;
            font-size: 0.88rem;
            font-weight: 500;
        }
        .sw-panel-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin: 0.35rem 0 0.45rem 0;
        }
        .sw-panel-id {
            font-size: 0.95rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .sw-badge {
            display: inline-block;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.18rem 0.6rem;
            white-space: nowrap;
        }
        .sw-badge-heavy {
            background: rgba(239, 68, 68, 0.18);
            color: #FCA5A5;
            border: 1px solid rgba(239, 68, 68, 0.4);
        }
        .sw-badge-moderate {
            background: rgba(249, 115, 22, 0.18);
            color: #FDBA74;
            border: 1px solid rgba(249, 115, 22, 0.4);
        }
        .sw-badge-borderline {
            background: rgba(245, 158, 11, 0.18);
            color: #FDE68A;
            border: 1px solid rgba(245, 158, 11, 0.4);
        }
        .sw-badge-clean {
            background: rgba(16, 185, 129, 0.18);
            color: #6EE7B7;
            border: 1px solid rgba(16, 185, 129, 0.4);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    st.session_state.setdefault("roi_enabled", True)
    st.session_state.setdefault("roi_array_kw", float(DEFAULT_ECONOMICS["array_kw"]))
    st.session_state.setdefault("roi_tariff", float(DEFAULT_ECONOMICS["tariff_pkr_per_kwh"]))
    st.session_state.setdefault("roi_wash_cost", float(DEFAULT_ECONOMICS["wash_cost_pkr"]))
    st.session_state.setdefault("roi_sun_hours", float(DEFAULT_ECONOMICS["peak_sun_hours"]))
    st.session_state.setdefault("roi_soiling_pct", float(DEFAULT_ECONOMICS["soiling_loss_pct"]))


def _render_verdict_banner(audit: ArrayAuditResult) -> None:
    if audit.array_verdict == "WASH_NOW":
        css_cls = "sw-verdict-wash"
        title = "WASH RECOMMENDED NOW"
    elif audit.array_verdict == "SPOT_CLEAN":
        css_cls = "sw-verdict-spot"
        title = "SPOT-CLEAN FLAGGED PANELS"
    else:
        css_cls = "sw-verdict-clean"
        title = "NO WASH NEEDED — SAVE WATER"

    summary = html.escape(audit.verdict_summary)
    st.markdown(
        f"""
        <div class="sw-verdict {css_cls}">
            <p class="sw-verdict-title">{title}</p>
            <p class="sw-verdict-summary">{summary}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _severity_badge_html(severity: str) -> str:
    styles = {
        "HEAVY_DUST": ("sw-badge-heavy", "Heavy Dust"),
        "MODERATE_DUST": ("sw-badge-moderate", "Moderate Dust"),
        "BORDERLINE": ("sw-badge-borderline", "Borderline"),
        "CLEAN": ("sw-badge-clean", "Clean"),
    }
    cls, label = styles.get(severity, ("sw-badge-borderline", html.escape(severity)))
    return f'<span class="sw-badge {cls}">{label}</span>'


def _format_asset_label(filename: str) -> str:
    stem = Path(filename).stem
    if stem.startswith("demo_"):
        stem = stem[len("demo_") :]
    return stem.replace("_", " ").title()


def _render_roi_card(audit: ArrayAuditResult) -> None:
    with st.container(border=True):
        h_left, h_right = st.columns([3, 1], vertical_alignment="center")
        with h_left:
            st.markdown("#### ROI & PKR Savings Calculator")
        with h_right:
            st.toggle("Enable ROI", key="roi_enabled")

        if not st.session_state["roi_enabled"] or not audit.economics:
            st.caption("Enable ROI above to estimate daily kWh loss, PKR impact, and payback days.")
            return

        econ = audit.economics
        in_col, out_col = st.columns([1.1, 1.3], gap="large")

        with in_col:
            r1a, r1b = st.columns(2)
            r1a.number_input("Array Size (kW)", min_value=0.0, step=1.0, key="roi_array_kw")
            r1b.number_input(
                "Peak Sun Hours / day",
                min_value=0.0,
                max_value=12.0,
                step=0.5,
                key="roi_sun_hours",
            )
            r2a, r2b = st.columns(2)
            r2a.number_input("Tariff (PKR / kWh)", min_value=0.0, step=5.0, key="roi_tariff")
            r2b.number_input("Wash Cost (PKR)", min_value=0.0, step=250.0, key="roi_wash_cost")
            st.slider(
                "Assumed Soiling Loss (%)",
                min_value=0.0,
                max_value=60.0,
                step=1.0,
                key="roi_soiling_pct",
            )

        with out_col:
            payback_str = (
                f"{econ['payback_days']:.1f} days"
                if econ["payback_days"] is not None
                else "No Wash Needed"
            )
            st.markdown(
                f"""
                <div class="sw-roi-grid">
                    <div class="sw-roi-tile">
                        <div class="sw-roi-label">Est. Daily Loss (Energy)</div>
                        <div class="sw-roi-value">{econ["est_daily_loss_kwh"]:.2f} kWh</div>
                    </div>
                    <div class="sw-roi-tile">
                        <div class="sw-roi-label">Est. Daily Loss (PKR)</div>
                        <div class="sw-roi-value">PKR {econ["est_daily_loss_pkr"]:,.0f}</div>
                    </div>
                    <div class="sw-roi-tile">
                        <div class="sw-roi-label">Est. 30-Day Loss</div>
                        <div class="sw-roi-value sw-roi-highlight">
                            PKR {econ["est_monthly_loss_pkr"]:,.0f}
                        </div>
                    </div>
                    <div class="sw-roi-tile">
                        <div class="sw-roi-label">Est. Wash Payback</div>
                        <div class="sw-roi-value sw-roi-highlight">{payback_str}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            monthly_loss = float(econ["est_monthly_loss_pkr"])
            wash_cost = float(econ["wash_cost_pkr"])
            if monthly_loss > 0.0:
                net_30d = monthly_loss - wash_cost
                if net_30d > 0.0:
                    callout = (
                        f"Estimated 30-day net recovery after wash cost: PKR {net_30d:,.0f}"
                    )
                else:
                    callout = (
                        "Wash cost exceeds 30-day loss; consider waiting or spot-cleaning."
                    )
            else:
                callout = (
                    "No soiling loss detected at the current threshold — "
                    "no wash expenditure needed."
                )

            st.markdown(
                f'<div class="sw-roi-callout">{html.escape(callout)}</div>',
                unsafe_allow_html=True,
            )
            st.caption(econ["disclaimer"])


def main() -> None:
    st.set_page_config(
        page_title="Automated Solar Wash — Dirty Solar Panel Detect",
        page_icon="☀️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()
    _init_session_state()

    detector, load_error = load_detector()

    with st.sidebar:
        st.header("Controls")

        with st.container(border=True):
            if detector is not None:
                st.success(f"**Model Ready:** `{detector.arch}`")
                st.caption(
                    f"Backend: `{detector.backend}`  |  "
                    f"Default tau*: `{detector.default_threshold:.2f}`"
                )
                active_detector = detector
            else:
                st.warning("No ONNX/classical weights found locally or on Hugging Face Hub.")
                use_preview = st.checkbox("Preview UI with Mock Scores", value=False)
                active_detector = _PreviewMockDetector() if use_preview else None
                if load_error:
                    with st.expander("Model loader details"):
                        st.code(load_error)

        default_tau = active_detector.default_threshold if active_detector is not None else 0.50
        st.session_state.setdefault("threshold_slider", float(default_tau))

        with st.container(border=True):
            st.subheader("Cleaning Sensitivity (tau)")
            c1, c2, c3 = st.columns(3)
            if c1.button("Max Output", width="stretch"):
                st.session_state["threshold_slider"] = 0.35
            if c2.button("Balanced", width="stretch"):
                st.session_state["threshold_slider"] = float(default_tau)
            if c3.button("Water Saver", width="stretch"):
                st.session_state["threshold_slider"] = 0.65

            threshold = st.slider(
                "Wash threshold (tau)",
                min_value=0.05,
                max_value=0.95,
                step=0.01,
                key="threshold_slider",
            )
            st.caption("Lower tau catches lighter dust; higher tau saves water.")

    st.markdown(
        """
        <div class="sw-header">
            <h1 class="sw-title">Automated Solar Wash</h1>
            <p class="sw-subtitle">Dirty Solar Panel Detect</p>
            <p class="sw-desc">
                Upload single rooftop solar panel photos or a ZIP batch to classify clean versus
                dusty modules using a quantized DeiT-Small Vision Transformer (ONNX INT8). Adjust
                cleaning sensitivity in real time, inspect localized dust heatmaps, estimate PKR
                payback savings, and export CSV or PDF reports.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_upload, tab_assets = st.tabs(["Upload Photos / ZIP", "Test Assets"])

    pending_items: list[tuple[str, bytes]] | None = None

    with tab_upload:
        with st.container(border=True):
            files = st.file_uploader(
                "Upload solar panel images (JPG, PNG, WEBP) or a .ZIP archive "
                "(max 30 images, 10 MB each)",
                type=["jpg", "jpeg", "png", "webp", "zip"],
                accept_multiple_files=True,
            )
            btn_label = (
                f"Analyze Uploaded Batch ({len(files)})"
                if files
                else "Analyze Uploaded Batch"
            )
            if st.button(btn_label, type="primary", disabled=not files):
                pending_items = [(f.name, f.getvalue()) for f in files]

    with tab_assets:
        demo_files = (
            sorted(
                p
                for p in DEMO_DIR.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            if DEMO_DIR.exists()
            else []
        )
        with st.container(border=True):
            if demo_files:
                st.caption(f"{len(demo_files)} test images found in `assets/demo_rooftop/`.")
                selected_files = [
                    p
                    for p in demo_files
                    if st.session_state.get(f"demo_sel_{p.name}", False)
                ]
                a1, a2 = st.columns(2)
                if a1.button(
                    f"Run All {len(demo_files)} Test Images",
                    type="primary",
                    width="stretch",
                ):
                    pending_items = [(p.name, p.read_bytes()) for p in demo_files]
                if a2.button(
                    f"Analyze Selected ({len(selected_files)})",
                    type="secondary",
                    disabled=not selected_files,
                    width="stretch",
                ):
                    pending_items = [(p.name, p.read_bytes()) for p in selected_files]

                thumbs = _load_demo_thumbnails(tuple(str(p) for p in demo_files))
                cols = st.columns(4)
                for idx, (name, thumb_bytes) in enumerate(thumbs):
                    with cols[idx % 4]:
                        st.image(thumb_bytes, width="stretch")
                        st.checkbox(
                            _format_asset_label(name),
                            key=f"demo_sel_{name}",
                        )
            else:
                st.info(
                    "`assets/demo_rooftop/` has no test images yet. Ensure sample "
                    "`.jpg`/`.png`/`.webp` images exist in `assets/demo_rooftop/`."
                )
                if st.button(
                    "Run Synthetic Preview Demo",
                    type="primary",
                    disabled=(active_detector is None),
                ):
                    pending_items = _generate_synthetic_preview_items()

    if pending_items is not None:
        if active_detector is None:
            st.error(
                "No model weights are loaded. Upload trained artifacts to HF Hub / `./models/` "
                "or enable **Preview UI with Mock Scores** in the sidebar."
            )
        else:
            raw_sig = hashlib.sha256(
                b"".join(name.encode("utf-8") + data for name, data in pending_items)
            ).hexdigest()
            if st.session_state.get("batch_hash") != raw_sig:
                loaded_imgs, warnings = load_uploads(pending_items)
                for w in warnings:
                    st.warning(w)
                if loaded_imgs:
                    with st.spinner(f"Scanning {len(loaded_imgs)} solar panel(s)..."):
                        b_hash, inferences = analyze_batch(
                            loaded_imgs, active_detector, batch_hash=raw_sig
                        )
                    st.session_state["batch_hash"] = b_hash
                    st.session_state["loaded_images"] = loaded_imgs
                    st.session_state["inferences"] = inferences
                    st.session_state["heatmaps"] = {}

    inferences: list[PanelInference] = st.session_state.get("inferences", [])
    loaded_images: list[LoadedImage] = st.session_state.get("loaded_images", [])
    batch_hash: str = st.session_state.get("batch_hash", "")

    if not inferences:
        with st.container(border=True):
            st.markdown("#### Ready to Inspect")
            st.write(
                "Upload rooftop panel photos or a `.zip` archive in **Upload Photos / ZIP**, "
                "or switch to **Test Assets** to run the repository sample images."
            )
        return

    economics_cfg = (
        {
            "array_kw": float(st.session_state["roi_array_kw"]),
            "tariff_pkr_per_kwh": float(st.session_state["roi_tariff"]),
            "wash_cost_pkr": float(st.session_state["roi_wash_cost"]),
            "peak_sun_hours": float(st.session_state["roi_sun_hours"]),
            "soiling_loss_pct": float(st.session_state["roi_soiling_pct"]),
        }
        if st.session_state["roi_enabled"]
        else None
    )

    t_eval = time.perf_counter()
    audit = evaluate_array(
        inferences=inferences,
        threshold=threshold,
        batch_hash=batch_hash,
        economics_cfg=economics_cfg,
    )
    re_eval_ms = (time.perf_counter() - t_eval) * 1000.0

    st.divider()
    _render_verdict_banner(audit)

    total_inf_ms = sum(inf.inference_ms for inf in inferences)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Panels Scanned", audit.total_panels, border=True)
    k2.metric("Wash Needed", f"{audit.wash_count} / {audit.total_panels}", border=True)
    k3.metric("Dusty Share", f"{audit.dusty_ratio:.0%}", border=True)
    k4.metric("Inference / Re-eval", f"{total_inf_ms:.0f} ms / {re_eval_ms:.2f} ms", border=True)

    _render_roi_card(audit)

    st.subheader("Panel Inspection Grid")
    dec_by_id = {d.panel_id: d for d in audit.panel_decisions}
    grid_cols = st.columns(3)
    for idx, inf in enumerate(inferences):
        dec = dec_by_id[inf.panel_id]
        with grid_cols[idx % 3]:
            with st.container(border=True):
                st.image(inf.thumbnail_bytes, width="stretch")
                st.markdown(
                    f'<div class="sw-panel-head">'
                    f'<span class="sw-panel-id">{html.escape(inf.panel_id)}</span>'
                    f'{_severity_badge_html(dec.severity)}'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.progress(
                    min(1.0, max(0.0, inf.p_dust)),
                    text=f"Soiling prob: {inf.p_dust:.1%}",
                )
                st.caption(f"Action: **{dec.action}**")

    if active_detector is not None and loaded_images:
        with st.container(border=True):
            st.subheader("Visual Dust-Zone Heatmap Inspector")
            panel_options = [img.panel_id for img in loaded_images]
            sel_col, btn_col = st.columns([3, 1], vertical_alignment="bottom")
            selected_id = sel_col.selectbox(
                "Select panel to inspect dust concentration",
                panel_options,
            )
            generate_clicked = btn_col.button("Generate Heatmap", width="stretch")

            selected_loaded = next(img for img in loaded_images if img.panel_id == selected_id)
            selected_inf = next(inf for inf in inferences if inf.panel_id == selected_id)

            heatmaps_cache: dict[str, Image.Image] = st.session_state.setdefault("heatmaps", {})
            if generate_clicked:
                with st.spinner("Computing 5x5 patch-occlusion dust map..."):
                    overlay, _ = generate_dust_heatmap(
                        selected_loaded.image,
                        active_detector,
                        grid_size=5,
                        base_prob=selected_inf.p_dust,
                    )
                heatmaps_cache[selected_id] = overlay

            if selected_id in heatmaps_cache:
                h1, h2 = st.columns(2)
                h1.image(
                    selected_loaded.image,
                    caption=f"Original — {selected_id}",
                    width="stretch",
                )
                h2.image(
                    heatmaps_cache[selected_id],
                    caption=f"Dust Sensitivity Overlay (p={selected_inf.p_dust:.1%})",
                    width="stretch",
                )

    with st.container(border=True):
        st.subheader("Inspection Results & Exports")
        df_out = pd.DataFrame(
            [
                {
                    "Panel ID": d.panel_id,
                    "Filename": d.filename,
                    "Soiling (%)": round(d.p_dust * 100.0, 1),
                    "Needs Wash": d.needs_wash,
                    "Severity": d.severity,
                    "Action": d.action,
                }
                for d in audit.panel_decisions
            ]
        )
        st.dataframe(
            df_out,
            width="stretch",
            hide_index=True,
            column_config={
                "Soiling (%)": st.column_config.ProgressColumn(
                    "Soiling Prob",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=100.0,
                ),
            },
        )

        csv_bytes = build_csv_bytes(audit)
        pdf_bytes = build_pdf_bytes(audit, inferences)
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download CSV Report",
            data=csv_bytes,
            file_name="solarwash_inspection.csv",
            mime="text/csv",
            width="stretch",
        )
        d2.download_button(
            "Download PDF Inspection Report",
            data=pdf_bytes,
            file_name="solarwash_inspection_report.pdf",
            mime="application/pdf",
            width="stretch",
        )


if __name__ == "__main__":
    main()
