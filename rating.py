import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Career Summary", layout="wide", page_icon="📋")

# ------------------------------------------------------------
# Teams
# ------------------------------------------------------------
TEAMS = [
    "GRG", "TAY", "SRA", "CRT", "KRS", "ADR", "GNN", "ASH",
    "HIL", "AMB", "BRK", "SZE", "TOR", "KEL", "RLY", "JRD",
    "SPH", "TRN", "CAS", "HAL", "ANG", "OLV", "AND", "BRE",
    "RSN", "RCH", "STF", "NTL", "BRN", "KAT", "LXI", "JLN",
]

# ------------------------------------------------------------
# Categories & default weights
# ------------------------------------------------------------
DEFAULT_WEIGHTS = {
    "League": 6.0,
    "Cup": 4.5,
    "SOE": 4.0,
    "SB": 10.0,
    "Cup KO": 0.60,
    "SOE SF": 0.50,
    "Double": 3.0,
    "Triple": 5.0,
}
CATEGORIES = list(DEFAULT_WEIGHTS.keys())

# Columns with a fixed per-season capacity
CAPPED_COLS = ["League", "Cup", "SOE", "SB", "Cup KO", "SOE SF"]
CAP_MULTIPLIERS = {
    "League": 1,
    "Cup": 1,
    "SOE": 1,
    "SB": 1,
    "Cup KO": 16,
    "SOE SF": 4,
}
UNCAPPPED_COLS = ["Double", "Triple"]

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def build_empty_df() -> pd.DataFrame:
    df = pd.DataFrame(0.0, index=TEAMS, columns=CATEGORIES)
    df.index.name = "Team"
    return df.reset_index()

def compute_career_rating(df: pd.DataFrame, weights: dict, seasons: int) -> pd.Series:
    """Per-season weighted score, z-scored to mean 50 / stdev 12, clamp 0-100."""
    s = max(int(seasons), 1)
    rates = df[CATEGORIES].astype(float) / s
    raw = sum(weights[c] * rates[c] for c in CATEGORIES)
    mean = raw.mean()
    std = raw.std(ddof=0)
    if std == 0 or np.isnan(std):
        rating = pd.Series(50.0, index=df.index)
    else:
        rating = 50.0 + 12.0 * (raw - mean) / std
    return rating.clip(lower=0.0, upper=100.0)

# ------------------------------------------------------------
# Session state
# ------------------------------------------------------------
if "data" not in st.session_state:
    st.session_state.data = build_empty_df()
if "weights" not in st.session_state:
    st.session_state.weights = DEFAULT_WEIGHTS.copy()
if "confirmed" not in st.session_state:
    st.session_state.confirmed = False
if "seasons" not in st.session_state:
    st.session_state.seasons = 1

# ------------------------------------------------------------
# Sidebar: seasons + weights + reset
# ------------------------------------------------------------
with st.sidebar:
    st.header("Season Settings")
    seasons = st.number_input(
        "Number of seasons (X)",
        min_value=1,
        max_value=1_000_000,
        value=int(st.session_state.seasons),
        step=1,
        key="seasons_input",
    )
    if seasons != st.session_state.seasons:
        st.session_state.seasons = seasons
        st.session_state.confirmed = False
        st.rerun()

    st.divider()
    st.header("Category Weights")
    st.caption("Per-season value for each category.")
    for cat in CATEGORIES:
        st.session_state.weights[cat] = st.number_input(
            cat,
            min_value=0.0,
            max_value=20.0,
            value=float(st.session_state.weights[cat]),
            step=0.1,
            key=f"w_{cat}",
        )

    st.divider()
    if st.button("Reset all inputs to 0"):
        st.session_state.data = build_empty_df()
        st.session_state.confirmed = False
        st.rerun()

# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.markdown("# 📋 Career Summary")
st.caption(
    "Enter raw career totals per team. Each capped column must sum exactly to its "
    "capacity (X, or X×16 / X×4) before you can confirm and calculate Career Ratings."
)

# ------------------------------------------------------------
# Input table
# ------------------------------------------------------------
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
            c: st.column_config.NumberColumn(c, min_value=0.0, format="%.0f")
            for c in CATEGORIES
        },
    },
)
st.session_state.data = edited.copy()
if "editor" in st.session_state:
    st.session_state.confirmed = False

# ------------------------------------------------------------
# Live capacity / remaining row
# ------------------------------------------------------------
X = int(st.session_state.seasons)
df = st.session_state.data
totals = df[CATEGORIES].sum(numeric_only=True)

bottom_row = {"Team": "Remaining / Total"}
validation_errors = []

for c in CAPPED_COLS:
    cap = X * CAP_MULTIPLIERS[c]
    remaining = cap - totals[c]
    bottom_row[c] = remaining
    if remaining != 0:
        validation_errors.append(
            f"{c}: entered {totals[c]:.0f} / capacity {cap:.0f} (remaining {remaining:.0f})"
        )

for c in UNCAPPPED_COLS:
    bottom_row[c] = totals[c]  # running total, no cap

st.markdown("**Capacity Balance**")
st.dataframe(
    pd.DataFrame([bottom_row]),
    use_container_width=True,
    hide_index=True,
    column_config={
        "Team": st.column_config.TextColumn("Team", width="small"),
        **{
            c: st.column_config.NumberColumn(c, format="%.0f")
            for c in CATEGORIES
        },
    },
)

# ------------------------------------------------------------
# Confirm button + validation
# ------------------------------------------------------------
st.divider()

confirm_clicked = st.button("✅ Confirm Entries", type="primary")

if confirm_clicked:
    if validation_errors:
        st.session_state.confirmed = False
        st.error(
            "Simulation rejected: entries do not balance to the number of seasons. "
            "Adjust values so every capped column has remaining = 0.\n\n"
            + "\n".join(f"- {e}" for e in validation_errors)
        )
    else:
        st.session_state.confirmed = True
        st.success("Entries confirmed. Career Ratings calculated below.")

# ------------------------------------------------------------
# Results (only after confirmation)
# ------------------------------------------------------------
if st.session_state.confirmed:
    result = st.session_state.data.copy()
    result["Career"] = compute_career_rating(
        result, st.session_state.weights, X
    )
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
else:
    st.info(
        "Career Ratings are hidden until you press **Confirm Entries** and all capped "
        "columns balance to zero."
    )
