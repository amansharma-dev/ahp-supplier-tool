import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

from ahp_engine import (
    calculate_ahp_weights,
    score_suppliers_direct,
    score_suppliers_pairwise,
)

st.set_page_config(
    page_title="AHP Supplier & 3PL Selection Tool",
    layout="wide",
)

CRITERIA = [
    "Cost",
    "Lead Time",
    "Reliability & OTIF",
    "Risk & Resilience",
]

DEFAULT_SUPPLIERS = [
    "UK FastFreight 3PL",
    "DoverLogistics",
    "EuroTransit",
    "CelticFreight",
]


def build_reciprocal_matrix(n: int, comparisons: dict[tuple[int, int], float]) -> np.ndarray:
    mat = np.ones((n, n), dtype=float)
    for (i, j), val in comparisons.items():
        safe_val = float(val) if val and val > 0 else 1.0
        mat[i, j] = safe_val
        mat[j, i] = 1.0 / safe_val
    return mat


st.title("AHP Supplier & 3PL Selection Tool")
st.caption("Multi-criteria decision analysis for UK procurement & 3PL evaluation")

# --- Sidebar: Mode & Criteria Weights ---
with st.sidebar:
    st.header("Evaluation Settings")
    mode = st.radio(
        "Scoring Mode",
        options=["Direct Scores (0–100)", "Full Two-Level Pairwise AHP"],
        index=0,
    )

    st.subheader("Criteria Importance (1–9 Saaty Scale)")
    # Derive criteria weights from pairwise comparisons vs Cost as anchor, then normalize
    imp_lead = st.slider("Lead Time vs Cost", 0.2, 5.0, 0.8, 0.1)
    imp_otif = st.slider("Reliability & OTIF vs Cost", 0.2, 5.0, 0.85, 0.1)
    imp_risk = st.slider("Risk & Resilience vs Cost", 0.2, 5.0, 0.6, 0.1)

    criteria_matrix = np.array(
        [
            [1.0, 1.0 / imp_lead, 1.0 / imp_otif, 1.0 / imp_risk],
            [imp_lead, 1.0, imp_otif / imp_lead, imp_risk / imp_lead],
            [imp_otif, imp_lead / imp_otif, 1.0, imp_risk / imp_otif],
            [imp_risk, imp_lead / imp_risk, imp_otif / imp_risk, 1.0],
        ],
        dtype=float,
    )
    criteria_res = calculate_ahp_weights(criteria_matrix)
    criteria_weights = criteria_res["weights"]

    cr_val = criteria_res["cr"]
    if criteria_res["is_consistent"]:
        st.success(f"Criteria CR: {cr_val:.3f} (Consistent < 0.10)")
    else:
        st.warning(f"Criteria CR: {cr_val:.3f} (Review priorities >= 0.10)")

    st.markdown("**Normalized Criteria Weights**")
    weights_df = pd.DataFrame(
        {
            "Criterion": CRITERIA,
            "Weight": np.round(criteria_weights, 3),
        }
    )
    st.dataframe(weights_df, hide_index=True, use_container_width=True)

# --- Main Area: Supplier Inputs & Scoring ---
if mode == "Direct Scores (0–100)":
    st.subheader("Supplier Direct Performance Scores (0–100)")
    default_df = pd.DataFrame(
        {
            "Supplier": DEFAULT_SUPPLIERS,
            "Cost": [88.0, 74.0, 62.0, 55.0],
            "Lead Time": [82.0, 70.0, 68.0, 60.0],
            "Reliability & OTIF": [86.0, 76.0, 65.0, 58.0],
            "Risk & Resilience": [79.0, 72.0, 64.0, 61.0],
        }
    )
    edited_df = st.data_editor(
        default_df,
        num_rows="dynamic",
        use_container_width=True,
        key="direct_scores_editor",
    )

    suppliers = edited_df["Supplier"].fillna("Unnamed").astype(str).tolist()
    ranked_df = score_suppliers_direct(edited_df, CRITERIA, criteria_weights)
    max_supplier_cr = None
else:
    st.subheader("Pairwise Supplier Comparison Matrices (Per Criterion)")
    st.info("Enter relative preference (1 = equal, 3 = moderate, 5 = strong). Reciprocals are mirrored automatically.")

    suppliers = DEFAULT_SUPPLIERS
    n_sup = len(suppliers)
    supplier_matrices: dict[str, np.ndarray] = {}
    tabs = st.tabs(CRITERIA)

    for tab, crit in zip(tabs, CRITERIA):
        with tab:
            init_mat = pd.DataFrame(np.ones((n_sup, n_sup)), index=suppliers, columns=suppliers)
            edited_mat = st.data_editor(
                init_mat,
                use_container_width=True,
                key=f"mat_{crit}",
            )
            arr = np.array(edited_mat, dtype=float, copy=True)
            # Enforce diagonal = 1 and positive reciprocals cleanly
            for i in range(n_sup):
                arr[i, i] = 1.0
                for j in range(i + 1, n_sup):
                    val = arr[i, j]
                    if not np.isfinite(val) or val <= 0:
                        val = 1.0
                    arr[i, j] = val
                    arr[j, i] = 1.0 / val
            supplier_matrices[crit] = arr

    ranked_df, diagnostics = score_suppliers_pairwise(
        suppliers=suppliers,
        criteria=CRITERIA,
        criteria_weights=criteria_weights,
        supplier_matrices=supplier_matrices,
    )
    max_supplier_cr = max(d["cr"] for d in diagnostics.values())

    cr_cols = st.columns(len(CRITERIA))
    for col, crit in zip(cr_cols, CRITERIA):
        c_cr = diagnostics[crit]["cr"]
        label = "OK" if diagnostics[crit]["is_consistent"] else "Check"
        col.metric(f"{crit} CR", f"{c_cr:.3f}", delta=label)

# --- KPI Strip ---
st.divider()
top_row = ranked_df.iloc[0]
k1, k2, k3 = st.columns(3)
k1.metric("Top Ranked Supplier", str(top_row["Supplier"]))
k2.metric("Top Weighted Score", f"{top_row['Weighted Score']:.4f}")
k3.metric("Suppliers Evaluated", str(len(ranked_df)))

# --- Chart & Breakdown Table ---
st.subheader("Weighted Rankings")
chart = (
    alt.Chart(ranked_df)
    .mark_bar(cornerRadiusEnd=4)
    .encode(
        x=alt.X("Weighted Score:Q", title="Weighted Score"),
        y=alt.Y("Supplier:N", sort="-x", title=None),
        tooltip=["Rank", "Supplier", "Weighted Score"],
    )
    .properties(height=240)
)
st.altair_chart(chart, use_container_width=True)

st.subheader("Score Breakdown")
st.dataframe(ranked_df, hide_index=True, use_container_width=True)

csv_bytes = ranked_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Evaluation Summary (CSV)",
    data=csv_bytes,
    file_name="ahp_supplier_ranking.csv",
    mime="text/csv",
)
