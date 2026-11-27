"""SolarWash — Automated Solar Wash Sensor Streamlit Web Application."""

from __future__ import annotations

import hashlib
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
    """Deterministic lightweight mock detector for local UI preview before Kaggle weights exist."""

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


def _render_verdict_banner(audit: ArrayAuditResult) -> None:
    if audit.array_verdict == "WASH_NOW":
        st.error(f"🔴 **WASH RECOMMENDED NOW** — {audit.verdict_summary}")
    elif audit.array_verdict == "SPOT_CLEAN":
        st.warning(f"🟡 **SPOT-CLEAN FLAGGED PANELS** — {audit.verdict_summary}")
    else:
        st.success(f"🟢 **NO WASH NEEDED — SAVE WATER** — {audit.verdict_summary}")


def _severity_badge(severity: str) -> str:
    badges = {
        "HEAVY_DUST": "🔴 Heavy Dust",
        "MODERATE_DUST": "🟠 Moderate Dust",
        "BORDERLINE": "🟡 Borderline",
        "CLEAN": "🟢 Clean",
    }
    return badges.get(severity, severity)


def main() -> None:
    st.set_page_config(
        page_title="SolarWash — Automated Solar Wash Sensor",
        page_icon="☀️",
        layout="wide",
    )

    st.title("☀️ SolarWash — Automated Solar Wash Sensor")
    st.caption(
        "Inspection & Wash/No-Wash Decision Assistant for Rooftop & Commercial Solar Arrays"
    )

    detector, load_error = load_detector()

    with st.sidebar:
        st.header("Inspection Controls")
        if detector is not None:
            st.success(f"**Model:** `{detector.arch}`")
            st.caption(
                f"Backend: `{detector.backend}` | Default tau*: `{detector.default_threshold:.2f}`"
            )
            active_detector = detector
        else:
            st.warning("No ONNX/classical weights found locally or on Hugging Face Hub yet.")
            use_preview = st.checkbox("Preview UI with Mock Scores", value=False)
            active_detector = _PreviewMockDetector() if use_preview else None
            if load_error:
                with st.expander("Model loader details"):
                    st.code(load_error)

        default_tau = active_detector.default_threshold if active_detector is not None else 0.50
        if "threshold_slider" not in st.session_state:
            st.session_state["threshold_slider"] = float(default_tau)

        st.subheader("Cleaning Sensitivity (tau)")
        c1, c2, c3 = st.columns(3)
        if c1.button("Max Output", use_container_width=True):
            st.session_state["threshold_slider"] = 0.35
        if c2.button("Balanced", use_container_width=True):
            st.session_state["threshold_slider"] = float(default_tau)
        if c3.button("Water Saver", use_container_width=True):
            st.session_state["threshold_slider"] = 0.65

        threshold = st.slider(
            "Wash threshold (tau)",
            min_value=0.05,
            max_value=0.95,
            step=0.01,
            key="threshold_slider",
            help="Lower tau catches lighter dust (maximizes kWh); higher tau saves water.",
        )

        with st.expander("💰 ROI / PKR Savings Calculator", expanded=True):
            enable_econ = st.checkbox("Include PKR economics estimate", value=True)
            array_kw = st.number_input(
                "Array Size (kW)", min_value=0.0, value=DEFAULT_ECONOMICS["array_kw"], step=1.0
            )
            tariff_pkr = st.number_input(
                "Tariff (PKR / kWh)",
                min_value=0.0,
                value=DEFAULT_ECONOMICS["tariff_pkr_per_kwh"],
                step=5.0,
            )
            wash_cost = st.number_input(
                "Wash Cost (PKR)",
                min_value=0.0,
                value=DEFAULT_ECONOMICS["wash_cost_pkr"],
                step=250.0,
            )
            sun_hours = st.number_input(
                "Peak Sun Hours / day",
                min_value=0.0,
                max_value=12.0,
                value=DEFAULT_ECONOMICS["peak_sun_hours"],
                step=0.5,
            )
            soiling_pct = st.number_input(
                "Assumed Soiling Loss (%)",
                min_value=0.0,
                max_value=60.0,
                value=DEFAULT_ECONOMICS["soiling_loss_pct"],
                step=1.0,
            )

        st.divider()
        st.info(
            "**Privacy Notice:** Uploaded or captured photos are processed purely in RAM "
            "and are never written to disk or sent to third-party APIs."
        )

    economics_cfg = (
        {
            "array_kw": array_kw,
            "tariff_pkr_per_kwh": tariff_pkr,
            "wash_cost_pkr": wash_cost,
            "peak_sun_hours": sun_hours,
            "soiling_loss_pct": soiling_pct,
        }
        if enable_econ
        else None
    )

    tab_upload, tab_camera, tab_demo = st.tabs(
        ["📁 Upload Photos / ZIP", "📷 Take Photo", "⚡ 1-Click Demo Rooftop Batch"]
    )

    pending_items: list[tuple[str, bytes]] | None = None

    with tab_upload:
        files = st.file_uploader(
            "Upload solar photos (JPG, PNG, WEBP) or a .ZIP archive (max 30 images, 10 MB each)",
            type=["jpg", "jpeg", "png", "webp", "zip"],
            accept_multiple_files=True,
        )
        if files and st.button("Analyze Uploaded Batch", type="primary"):
            pending_items = [(f.name, f.getvalue()) for f in files]

    with tab_camera:
        cam_photo = st.camera_input("Capture a solar panel photo")
        if cam_photo is not None and st.button("Analyze Camera Photo", type="primary"):
            pending_items = [("camera_capture.jpg", cam_photo.getvalue())]

    with tab_demo:
        demo_files = (
            sorted(
                p for p in DEMO_DIR.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            if DEMO_DIR.exists()
            else []
        )
        if demo_files:
            st.write(
                f"Ready: **{len(demo_files)} real hold-out test solar photos** "
                "in `assets/demo_rooftop/`."
            )
            if st.button("Run Demo Rooftop Inspection", type="primary"):
                pending_items = [(p.name, p.read_bytes()) for p in demo_files]
        else:
            st.info(
                "`assets/demo_rooftop/` has no demo photos yet. Run NB02 on Kaggle and execute "
                "`python scripts/build_demo_pack.py --zip models/demo_rooftop.zip`."
            )
            if st.button("Run Synthetic Preview Demo", disabled=(active_detector is None)):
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
        st.markdown(
            "### Get Started\n"
            "Select an input tab above to inspect solar panels, adjust the sensitivity slider "
            "in real time, visualize dust zones, and download a PDF + CSV Cleaning Report."
        )
        return

    # Instant threshold re-evaluation (< 5 ms, zero re-inference)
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
    k1.metric("Panels Scanned", audit.total_panels)
    k2.metric("Wash Needed", f"{audit.wash_count} / {audit.total_panels}")
    k3.metric("% Dusty", f"{audit.dusty_ratio:.0%}")
    k4.metric("Inference / Re-eval", f"{total_inf_ms:.0f} ms / {re_eval_ms:.2f} ms")

    if audit.economics:
        econ = audit.economics
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Est. Daily Loss (kWh)", f"{econ['est_daily_loss_kwh']:.2f} kWh")
        e2.metric("Est. Daily Loss (PKR)", f"PKR {econ['est_daily_loss_pkr']:,.0f}")
        e3.metric("Est. Monthly Loss", f"PKR {econ['est_monthly_loss_pkr']:,.0f}")
        payback_str = (
            f"{econ['payback_days']:.1f} days" if econ["payback_days"] is not None else "N/A"
        )
        e4.metric("Est. Wash Payback", payback_str)
        st.caption(f"ℹ️ {econ['disclaimer']}")

    st.subheader("Panel Inspection Grid")
    dec_by_id = {d.panel_id: d for d in audit.panel_decisions}
    cols = st.columns(3)
    for idx, inf in enumerate(inferences):
        dec = dec_by_id[inf.panel_id]
        with cols[idx % 3]:
            st.image(inf.thumbnail_bytes, use_container_width=True)
            st.markdown(f"**{inf.panel_id}**")
            st.progress(min(1.0, max(0.0, inf.p_dust)), text=f"Soiling prob: {inf.p_dust:.1%}")
            st.caption(f"{_severity_badge(dec.severity)}  •  Action: **{dec.action}**")

    if active_detector is not None and loaded_images:
        st.subheader("Visual Dust-Zone Heatmap Inspector")
        panel_options = [img.panel_id for img in loaded_images]
        selected_id = st.selectbox("Select a panel to inspect dust concentration", panel_options)
        selected_loaded = next(img for img in loaded_images if img.panel_id == selected_id)
        selected_inf = next(inf for inf in inferences if inf.panel_id == selected_id)

        heatmaps_cache: dict[str, Image.Image] = st.session_state.setdefault("heatmaps", {})
        if st.button("Generate Dust Heatmap"):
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
                selected_loaded.image, caption=f"Original — {selected_id}", use_container_width=True
            )
            h2.image(
                heatmaps_cache[selected_id],
                caption=f"Dust Sensitivity Overlay (p={selected_inf.p_dust:.1%})",
                use_container_width=True,
            )

    st.subheader("Inspection Results & Exports")
    df_out = pd.DataFrame(
        [
            {
                "Panel ID": d.panel_id,
                "Filename": d.filename,
                "P(Dusty)": round(d.p_dust, 4),
                "Needs Wash": d.needs_wash,
                "Severity": d.severity,
                "Action": d.action,
            }
            for d in audit.panel_decisions
        ]
    )
    st.dataframe(df_out, use_container_width=True, hide_index=True)

    csv_bytes = build_csv_bytes(audit)
    pdf_bytes = build_pdf_bytes(audit, inferences)
    d1, d2 = st.columns(2)
    d1.download_button(
        "⬇️ Download CSV Report",
        data=csv_bytes,
        file_name="solarwash_inspection.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "⬇️ Download PDF Inspection Report",
        data=pdf_bytes,
        file_name="solarwash_inspection_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )


if __name__ == "__main__":
    main()
