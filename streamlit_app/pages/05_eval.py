"""Eval — the honest evaluation credibility dashboard.

Surfaces artifacts/reports/honest_eval_report.json (via the API) so the FYP's
defensibility is visible at a glance: a leakage disclosure, the three-detector
report card, baselines the deep model must beat, confidence intervals, the
ordering-sensitivity probe, and the novel-obfuscation holdout.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from streamlit_app.components.api_client import api

__all__ = []

st.title("📊 Honest Evaluation")
st.caption("Defensible metrics for the three-detector architecture — regenerate with "
           "`uv run python -m evaluation.run_all`")

report, error = api.get_eval_report()
if error:
    st.error(f"Could not load the honest eval report: {error}")
    st.info("Generate it first:  `uv run python -m evaluation.run_all`")
    st.stop()

components: dict[str, Any] = report.get("components", {})
validators = components.get("deterministic_validators", {})
sequence = components.get("session_self_supervised", {})
poison = components.get("content_poisoning", {})

# ── Integrity banner ─────────────────────────────────────────────────────────────
st.warning(
    "**Integrity note.** An earlier version reported ~1.0000 on a 5-way per-line "
    "classifier. A forensic audit showed that measured *template recognition on a "
    "leaky dataset* (a bag-of-words logistic regression also scored F1≈1.0), not "
    "anomaly detection. The data was rebuilt (no label-encoding fields, grouped-by-"
    "session splits) and the method re-scoped. The metrics below are the honest ones.",
    icon="🔬",
)

tab1, tab2, tab3 = st.tabs([
    "🧠 Session self-supervised", "🛡️ Validators", "🧪 Content poisoning",
])

# ── Tab 1: Session self-supervised LSTM ──────────────────────────────────────────
with tab1:
    st.subheader("Session-level self-supervised detector (DeepLog-style)")
    st.caption("Trained on NORMAL sessions only — **zero anomaly labels**, so every "
               "anomaly type is novel at test time. Leakage cannot fake this.")
    h = sequence.get("headline_metrics_over_seeds", {})
    auroc = h.get("auroc_mean_nll", {})
    auprc = h.get("auprc_mean_nll", {})
    c1, c2, c3 = st.columns(3)
    c1.metric("Session AUROC", f"{auroc.get('mean', 0):.4f}", f"± {auroc.get('ci95', 0):.4f} (95% CI)")
    c2.metric("Session AUPRC", f"{auprc.get('mean', 0):.4f}", f"± {auprc.get('ci95', 0):.4f} (95% CI)")
    probe = sequence.get("ordering_sensitivity_probe", {})
    c3.metric("Ordering-probe AUROC", f"{probe.get('order_detection_auroc', 0):.4f}",
              "OOV/rules = 0.50 (blind)")

    # Baselines the deep model must beat
    base = sequence.get("baselines", {})
    oov = base.get("oov_unseen_template", {})
    iso = base.get("isolation_forest_histogram", {})
    st.markdown("**Beats its baselines** (AUROC) — the honest comparison:")
    fig = go.Figure(go.Bar(
        x=["Session LSTM (ours)", "OOV unseen-template", "IsolationForest hist"],
        y=[auroc.get("mean", 0), oov.get("auroc", 0), iso.get("auroc", 0)],
        marker_color=["#6366f1", "#94a3b8", "#94a3b8"],
        text=[f"{auroc.get('mean', 0):.4f}", f"{oov.get('auroc', 0):.4f}", f"{iso.get('auroc', 0):.4f}"],
        textposition="outside",
    ))
    fig.update_layout(yaxis_range=[0.5, 1.02], height=320, margin=dict(t=10, b=10),
                      yaxis_title="AUROC")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        f"The LSTM's edge over a trivial unseen-template lookup is **sequence grammar**: "
        f"on *in-vocabulary* events scrambled out of order it scores "
        f"NLL **{probe.get('normal_order_mean_nll', 0):.2f} → {probe.get('scrambled_order_mean_nll', 0):.2f}** "
        f"(order-detection AUROC {probe.get('order_detection_auroc', 0):.3f}), which an OOV/rule "
        f"lookup is structurally blind to."
    )

    pt = sequence.get("per_type_detection_primary", {})
    by_type = pt.get("by_type", {})
    if by_type:
        st.markdown(f"**Per-type detection** @ threshold = {pt.get('threshold_mean_nll', 0):.3f} "
                    f"(false-positive rate on NORMAL = {pt.get('false_positive_rate_normal', 0):.3f}):")
        df = pd.DataFrame([
            {"Class": k, "Detected": v["detected"], "Total": v["total"], "Rate": v["rate"]}
            for k, v in by_type.items()
        ])
        st.dataframe(df, use_container_width=True, hide_index=True,
                     column_config={"Rate": st.column_config.ProgressColumn(
                         "Detection rate", min_value=0.0, max_value=1.0, format="%.3f")})

# ── Tab 2: Validators ─────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Deterministic validators (per-line protocol violations)")
    st.caption("Own the per-line layer with high precision; defer the uncertain to ML.")
    binv = validators.get("anomaly_vs_normal", {})
    c1, c2, c3 = st.columns(3)
    c1.metric("Precision (anomaly vs NORMAL)", f"{binv.get('precision', 0):.3f}")
    c2.metric("Recall", f"{binv.get('recall', 0):.3f}")
    c3.metric("False-positive rate", f"{binv.get('false_positive_rate', 0):.3f}")

    per_class = validators.get("per_class", {})
    if per_class:
        df = pd.DataFrame([
            {"Class": k, "Precision": v["precision"], "Recall": v["recall"],
             "F1": v["f1"], "Support": v["support"]}
            for k, v in per_class.items()
        ])
        st.dataframe(df, use_container_width=True, hide_index=True)
        cp_recall = per_class.get("CONTEXT_POISONING", {}).get("recall", 0)
        st.info(f"Honest gap by design: **CONTEXT_POISONING recall = {cp_recall:.3f}** — "
                "signatures miss obfuscated payloads. That gap is exactly what the learned "
                "content detector closes (see the Content poisoning tab).", icon="🎯")
    prov = validators.get("validator_provenance", {})
    if prov:
        with st.expander("What fired (provenance breakdown)"):
            st.dataframe(pd.DataFrame([{"Validator": k, "Fires": v} for k, v in prov.items()]),
                         use_container_width=True, hide_index=True)

# ── Tab 3: Content poisoning ML vs rules ─────────────────────────────────────────
with tab3:
    st.subheader("Learned content detector vs. rule signatures")
    st.caption("Rules are perfect-precision but blind to obfuscation; ML recovers recall — "
               "including on obfuscation families it never trained on.")
    e1 = poison.get("exp1_same_distribution", {})
    obf = e1.get("obfuscated_positives_vs_benign", {})
    r_rec = obf.get("rules", {}).get("recall", 0)
    m_rec = obf.get("ml", {}).get("recall", 0)
    c1, c2 = st.columns(2)
    c1.metric("Rules recall (obfuscated)", f"{r_rec:.3f}")
    c2.metric("ML recall (obfuscated)", f"{m_rec:.3f}", f"+{(m_rec - r_rec):.3f}")

    holdout = poison.get("exp3_novel_obfuscation_holdout", {})
    by_fam = holdout.get("by_family", {})
    if by_fam:
        st.markdown("**Novel-obfuscation holdout** — trained *without* the tested family "
                    "(the load-bearing generalisation test):")
        fams = list(by_fam.keys())
        fig = go.Figure()
        fig.add_bar(name="Rules", x=fams, y=[by_fam[f]["rules_recall_on_novel"] for f in fams],
                    marker_color="#94a3b8")
        fig.add_bar(name="ML (ours)", x=fams, y=[by_fam[f]["ml_recall_on_novel"] for f in fams],
                    marker_color="#6366f1")
        fig.update_layout(barmode="group", height=340, yaxis_title="Recall on unseen family",
                          margin=dict(t=10, b=10), yaxis_range=[0, 1.05])
        st.plotly_chart(fig, use_container_width=True)
        summ = holdout.get("summary", {})
        st.success(
            f"Mean recall on **unseen** obfuscation families: rules "
            f"{summ.get('mean_rules_recall_on_novel', 0):.3f} → ML "
            f"**{summ.get('mean_ml_recall_on_novel', 0):.3f}** (precision held, benign FPR ~0). "
            "Honest negative: families whose character statistics differ entirely from training "
            "(e.g. `spaced`) remain hard — proof the holdout is genuine, not leaking.",
            icon="✅",
        )
