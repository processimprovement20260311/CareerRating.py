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
# Columns, weights, capacities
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
    df = df.copy()
    for c in CATEGORIES:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df

def compute_career_rating(df: pd.DataFrame, weights: dict, seasons: int) -> pd.Series:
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
    save_df = st.session_state.data.copy()
    save_df.insert(0, "Seasons", int(st.session_state.seasons))
    csv_payload = save_df.to_csv(index=False).encode("utf-8")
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
                loaded_full = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
            except UnicodeDecodeError:
                loaded_full = pd.read_csv(io.BytesIO(raw), encoding="latin-1")

            required = ["Team"] + CATEGORIES
            missing_cols = [c for c in required if c not in loaded_full.columns]
            if missing_cols:
                st.error("Missing required column(s): " + ", ".join(missing_cols))
            else:
                # Restore Seasons if present
                if "Seasons" in loaded_full.columns:
                    try:
                        f_seasons = int(
                            pd.to_numeric(loaded_full["Seasons"].dropna().iloc[0], errors="coerce")
                        )
                        if f_seasons >= 1:
                            st.session_state.seasons = f_seasons
                    except Exception:
                        pass

                loaded = loaded_full[required].copy()
                loaded["Team"] = loaded["Team"].astype(str).str.strip()
                loaded = clean_df(loaded)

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

                loaded = loaded[loaded["Team"].isin(TEAMS)]
                loaded = loaded.set_index("Team").reindex(TEAMS).reset_index()
                loaded = clean_df(loaded)

                st.session_state.data = loaded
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
    "Enter career totals per team. Use the toolbar above the table to bulk-fill or clear "
    "individual columns. All capped columns must read 0 in the countdown row to confirm."
)

# ------------------------------------------------------------
# Calculate live totals & validation before rendering toolbar
# ------------------------------------------------------------
X = int(st.session_state.seasons)
df = st.session_state.data
totals = df[CATEGORIES].sum(numeric_only=True)

validation_errors = []
over_cols = set()
under_cols = set()

for c in CAPPED_COLS:
    cap = X * CAP_MULTIPLIERS[c]
    remaining = cap - totals[c]
    if remaining > 0:
        under_cols.add(c)
        validation_errors.append(
            f"{c}: entered {totals[c]:.0f} / capacity {cap:.0f} (still need {remaining:.0f})"
        )
    elif remaining < 0:
        over = -remaining
        over_cols.add(c)
        validation_errors.append(
            f"{c}: entered {totals[c]:.0f} / capacity {cap:.0f} (OVER by {over:.0f})"
        )

# ------------------------------------------------------------
# Column Toolbar (above the table): Bulk Fill + Clear Column
# ------------------------------------------------------------
st.subheader("Column Tools")

tab_labels = CAPPED_COLS + UNCAPPPED_COLS
tool_tabs = st.tabs(tab_labels)

for idx, col in enumerate(tab_labels):
    with tool_tabs[idx]:
        is_capped = col in CAPPED_COLS
        if is_capped:
            cap = X * CAP_MULTIPLIERS[col]
            entered = totals[col]
            rem = cap - entered
            c1, c2, c3 = st.columns([1, 1, 1])
            with c1:
                st.metric(
                    f"{col} Capacity",
                    f"{cap:,.0f}",
                    delta=f"Remaining: {rem:,.0f}",
                    delta_color="normal" if rem == 0 else ("inverse" if rem < 0 else "off"),
                )
            with c2:
                if st.button(
                    f"✨ Bulk Fill {col}",
                    key=f"bulk_{col}",
                    use_container_width=True,
                    disabled=(rem <= 0),
                ):
                    # Distribute remaining evenly across teams with 0 in this column,
                    # or across all teams if all have values.
                    zero_teams = df.index[df[col] == 0].tolist()
                    target_idx = zero_teams if len(zero_teams) > 0 else df.index.tolist()
                    if len(target_idx) > 0 and rem > 0:
                        base = rem // len(target_idx)
                        extra = rem % len(target_idx)
                        for i, row_i in enumerate(target_idx):
                            df.at[row_i, col] += base + (1 if i < extra else 0)
                        st.session_state.data = clean_df(df)
                        bump_editor()
                        st.rerun()
            with c3:
                if st.button(
                    f"🧹 Clear {col}",
                    key=f"clear_{col}",
                    use_container_width=True,
                ):
                    st.session_state.data[col] = 0.0
                    bump_editor()
                    st.rerun()
        else:
            c1, c2 = st.columns([1, 1])
            with c1:
                st.metric(f"{col} Total", f"{totals[col]:,.0f}")
            with c2:
                if st.button(
                    f"🧹 Clear {col}",
                    key=f"clear_{col}",
                    use_container_width=True,
                ):
                    st.session_state.data[col] = 0.0
                    bump_editor()
                    st.rerun()

# ------------------------------------------------------------
# Live status banner
# ------------------------------------------------------------
if not validation_errors:
    st.success("✅ All capped columns are balanced (remaining = 0). Ready to confirm.")
else:
    st.warning(
        f"⚠️ {len(validation_errors)} capped column(s) not balanced. "
        "Adjust values or use Bulk Fill / Clear tools above."
    )

# ------------------------------------------------------------
# Input table
# ------------------------------------------------------------
st.subheader("Inputs")

edited = st.data_editor(
    st.session_state.data,
    key=f"editor_{st.session_state.editor_version}",
    use_container_width=True,
    hide_index=True,
    num_rows="fixed",
    column_config={
        "Team": st.column_config.TextColumn("Team", disabled=True, pinned=True),
        **{
            c: st.column_config.NumberColumn(c, min_value=0.0, format="%.0f")
            for c in CATEGORIES
        },
    },
)
st.session_state.data = clean_df(edited)
st.session_state.confirmed = False

# ------------------------------------------------------------
# Countdown / Balance row (fixed style index includes Team)
# ------------------------------------------------------------
st.markdown("**Countdown / Balance**")

display_bottom = {"Team": "Remaining / Total"}
for c in CAPPED_COLS:
    cap = X * CAP_MULTIPLIERS[c]
    remaining = cap - totals[c]
    if remaining > 0:
        display_bottom[c] = f"{remaining:.0f}"
    elif remaining < 0:
        display_bottom[c] = f"+{-remaining:.0f} over"
    else:
        display_bottom[c] = "0"
for c in UNCAPPPED_COLS:
    display_bottom[c] = f"{totals[c]:,.0f}"

bottom_df = pd.DataFrame([display_bottom])

def style_bottom(row):
    styles = {}
    styles["Team"] = "font-weight:bold;color:#e5e7eb;"
    for c in CATEGORIES:
        if c in over_cols:
            styles[c] = "background-color:#7f1d1d;color:#fecaca;font-weight:bold;"
        elif c in under_cols:
            styles[c] = "color:#fbbf24;font-weight:bold;"
        elif c in CAPPED_COLS:
            styles[c] = "color:#86efac;font-weight:bold;"
        else:
            styles[c] = "color:#93c5fd;"
    return pd.Series(styles)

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
            "Team": st.column_config.TextColumn("Team", width="small", pinned=True),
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
