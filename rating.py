import io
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
# Columns & weights
# ------------------------------------------------------------
CATEGORIES = [
    "SB", "League", "Cup", "SOE", "Playoffs",
    "Cup KO", "SOE SF", "Double", "Triple",
]

DEFAULT_WEIGHTS = {
    "SB": 10.0,
    "League": 6.0,
    "Cup": 4.5,
    "SOE": 4.0,
    "Playoffs": 1.5,
    "Cup KO": 0.60,
    "SOE SF": 0.50,
    "Double": 3.0,
    "Triple": 5.0,
}

# Capped columns: per-season capacity multiplier
CAP_MULTIPLIERS = {
    "SB": 1,
    "League": 1,
    "Cup": 1,
    "SOE": 1,
    "Playoffs": 14,
    "Cup KO": 16,
    "SOE SF": 4,
}
CAPPED_COLS = list(CAP_MULTIPLIERS.keys())
UNCAPPPED_COLS = ["Double", "Triple"]

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def build_empty_df() -> pd.DataFrame:
    df = pd.DataFrame(0.0, index=TEAMS, columns=CATEGORIES)
    df.index.name = "Team"
    return df.reset_index()

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce category columns to numeric and fill blanks/NaN with 0."""
    df = df.copy()
    for c in CATEGORIES:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df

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
if "editor_version" not in st.session_state:
    st.session_state.editor_version = 0

def bump_editor():
    st.session_state.editor_version += 1
    st.session_state.confirmed = False

# ------------------------------------------------------------
# Sidebar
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
    st.header("Save / Load")
    csv_bytes = st.session_state.data.copy()
    csv_bytes.insert(0, "Seasons", int(st.session_state.seasons))
    csv_payload = csv_bytes.to_csv(index=False).encode("utf-8")
    st.download_button(
        "💾 Download entries (CSV)",
        data=csv_payload,
        file_name="career_entries.csv",
        mime="text/csv",
        use_container_width=True,
    )

    uploaded = st.file_uploader("📂 Load entries (CSV)", type=["csv"])
    if uploaded is not None:
        try:
            raw = uploaded.getvalue()
            try:
                loaded = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
            except UnicodeDecodeError:
                loaded = pd.read_csv(io.BytesIO(raw), encoding="latin-1")

            required = ["Team"] + CATEGORIES
            missing_cols = [c for c in required if c not in loaded.columns]
            if missing_cols:
                st.error("Missing required column(s): " + ", ".join(missing_cols))
            else:
                loaded = loaded[required].copy()
                loaded["Team"] = loaded["Team"].astype(str).str.strip()
                loaded = clean_df(loaded)

                # Fill missing teams with 0, warn
                present = set(loaded["Team"])
                missing_teams = [t for t in TEAMS if t not in present]
                if missing_teams:
                    st.warning(
                        "Teams not found in file (filled with 0): "
                        + ", ".join(missing_teams)
                    )
                    extra = pd.DataFrame(0.0, index=missing_teams, columns=CATEGORIES)
                    extra.insert(0, "Team", missing_teams)
                    loaded = pd.concat([loaded, extra], ignore_index=True)

                # Keep only known teams, enforce canonical order
                loaded = loaded[loaded["Team"].isin(TEAMS)]
                loaded = loaded.set_index("Team").reindex(TEAMS).reset_index()
                loaded = clean_df(loaded)

                st.session_state.data = loaded
                if "Seasons" in pd.read_csv(io.BytesIO(raw), nrows=1, encoding="utf-8-sig").columns:
                    try:
                        f_seasons = int(
                            pd.to_numeric(
                                pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")["Seasons"]
                                .dropna()
                                .iloc[0],
                                errors="coerce",
                            )
                        )
                        if f_seasons >= 1:
                            st.session_state.seasons = f_seasons
                    except Exception:
                        pass

                bump_editor()
                st.success("Entries loaded successfully.")
                st.rerun()
        except Exception as e:
            st.error(f"Could not read file: {e}")

    st.divider()
    if st.button("🧹 Reset all inputs to 0", use_container_width=True):
        st.session_state.data = build_empty_df()
        bump_editor()
        st.rerun()

# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.markdown("# 📋 Career Summary")
st.caption(
    "Enter raw career totals per team. The bottom row counts down what still needs "
    "to be entered per column. All capped columns must read exactly 0 before Confirm."
)

# ------------------------------------------------------------
# Input table (versioned key so resets/loads refresh the widget)
# ------------------------------------------------------------
st.subheader("Inputs")

edited = st.data_editor(
    st.session_state.data,
    key=f"editor_{st.session_state.editor_version}",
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
st.session_state.data = clean_df(edited)
st.session_state.confirmed = False

# ------------------------------------------------------------
# Live countdown row
# ------------------------------------------------------------
X = int(st.session_state.seasons)
df = st.session_state.data
totals = df[CATEGORIES].sum(numeric_only=True)

bottom_row = {"Team": "Remaining / Total"}
display_bottom = {"Team": "Remaining / Total"}
validation_errors = []
over_cols = set()
under_cols = set()

for c in CAPPED_COLS:
    cap = X * CAP_MULTIPLIERS[c]
    remaining = cap - totals[c]
    bottom_row[c] = remaining
    if remaining > 0:
        display_bottom[c] = f"{remaining:.0f}"
        under_cols.add(c)
        validation_errors.append(
            f"{c}: entered {totals[c]:.0f} / capacity {cap:.0f} (still need {remaining:.0f})"
        )
    elif remaining < 0:
        over = -remaining
        display_bottom[c] = f"+{over:.0f} over"
        over_cols.add(c)
        validation_errors.append(
            f"{c}: entered {totals[c]:.0f} / capacity {cap:.0f} (OVER by {over:.0f})"
        )
    else:
        display_bottom[c] = "0"

for c in UNCAPPPED_COLS:
    bottom_row[c] = totals[c]
    display_bottom[c] = f"{totals[c]:.0f}"

st.markdown("**Countdown / Balance**")

def style_bottom(row):
    styles = {}
    for c in CATEGORIES:
        if c in over_cols:
            styles[c] = "background-color:#7f1d1d;color:#fecaca;font-weight:bold;"
        elif c in under_cols:
            styles[c] = "color:#fbbf24;font-weight:bold;"
        elif c in CAPPED_COLS:
            styles[c] = "color:#86efac;font-weight:bold;"
        else:
            styles[c] = "color:#93c5fd;"
    return styles

bottom_df = pd.DataFrame([display_bottom])
st.dataframe(
    bottom_df.style.apply(style_bottom, axis=1),
    use_container_width=True,
    hide_index=True,
)

# ------------------------------------------------------------
# Confirm button
# ------------------------------------------------------------
st.divider()
confirm_clicked = st.button("✅ Confirm Entries", type="primary")

if confirm_clicked:
    if validation_errors:
        st.session_state.confirmed = False
        st.error(
            "Simulation rejected: entries do not balance to the number of seasons.\n\n"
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
        "Career Ratings are hidden until you press **Confirm Entries** and every "
        "capped column countdown reads exactly 0."
    )
