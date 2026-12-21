import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Career Summary", layout="wide", page_icon="📋")

TEAMS = [
    "GRG", "TAY", "SRA", "CRT", "KRS", "ADR", "GNN", "ASH",
    "HIL", "AMB", "BRK", "SZE", "TOR", "KEL", "RLY", "JRD",
    "SPH", "TRN", "CAS", "HAL", "ANG", "OLV", "AND", "BRE",
    "RSN", "RCH", "STF", "NTL", "BRN", "KAT", "LXI", "JLN",
]

DEFAULT_WEIGHTS = {
    "LG": 6.0,
    "Cup": 4.5,
    "SOE": 4.0,
    "SB": 10.0,
    "Cup KO": 0.60,
    "SOE SF": 0.50,
    "Double": 3.0,
    "Triple": 5.0,
}

CATEGORIES = list(DEFAULT_WEIGHTS.keys())


def build_empty_df() -> pd.DataFrame:
    df = pd.DataFrame(0.0, index=TEAMS, columns=CATEGORIES)
    df.index.name = "Team"
    return df.reset_index()


def compute_career_rating(df: pd.DataFrame, weights: dict) -> pd.Series:
    raw = (
        weights["SB"] * df["SB"]
        + weights["LG"] * df["LG"]
        + weights["Cup"] * df["Cup"]
        + weights["SOE"] * df["SOE"]
        + weights["Cup KO"] * df["Cup KO"]
        + weights["SOE SF"] * df["SOE SF"]
        + weights["Double"] * df["Double"]
        + weights["Triple"] * df["Triple"]
    )
    mean = raw.mean()
    std = raw.std(ddof=0)
    if std == 0 or np.isnan(std):
        rating = pd.Series(50.0, index=df.index)
    else:
        rating = 50.0 + 12.0 * (raw - mean) / std
    return rating.clip(lower=0.0, upper=100.0)


if "data" not in st.session_state:
    st.session_state.data = build_empty_df()
if "weights" not in st.session_state:
    st.session_state.weights = DEFAULT_WEIGHTS.copy()

with st.sidebar:
    st.header("Rating Weights")
    st.caption("Per-season value for each category.")
    for cat in CATEGORIES:
        st.session_state.weights[cat] = st.number_input(
            cat, min_value=0.0, max_value=20.0,
            value=float(st.session_state.weights[cat]),
            step=0.1, key=f"w_{cat}",
        )
    st.divider()
    if st.button("Reset all inputs to 0"):
        st.session_state.data = build_empty_df()
        st.rerun()

st.markdown("# 📋 Career Summary")
st.caption(
    "Enter per-season averages for each category. Career Rating = "
    "z-normalized weighted score (mean 50, stdev 12, clamped 0–100)."
)

st.subheader("Inputs")
edited = st.data_editor(
    st.session_state.data,
    key="editor",
    use_container_width=True,
    hide_index=True,
    num_rows="fixed",
    column_config={
        "Team": st.column_config.TextColumn("Team", disabled=True),
        **{
            c: st.column_config.NumberColumn(c, min_value=0.0, format="%.3f")
            for c in CATEGORIES
        },
    },
)
st.session_state.data = edited.copy()

result = st.session_state.data.copy()
result["Career"] = compute_career_rating(result, st.session_state.weights)
result = result[["Team", "Career"] + CATEGORIES]
result = result.sort_values("Career", ascending=False).reset_index(drop=True)

st.subheader("Results (sortable)")
st.dataframe(
    result,
    use_container_width=True,
    hide_index=True,
    height=32 * 38 + 40,
    column_config={
        "Team": st.column_config.TextColumn("Team", width="small"),
        "Career": st.column_config.ProgressColumn(
            "Career", min_value=0.0, max_value=100.0, format="%.2f"
        ),
        **{
            c: st.column_config.NumberColumn(c, format="%.0f")
            for c in CATEGORIES
        },
    },
)

csv = result.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download results as CSV",
    data=csv,
    file_name="career_summary.csv",
    mime="text/csv",
)
