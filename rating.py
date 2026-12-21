import io
import json
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Career Summary", layout="wide", page_icon="📋")

# ------------------------------------------------------------
# Teams & Categories
# ------------------------------------------------------------
TEAMS = [
    "GRG", "TAY", "SRA", "CRT", "KRS", "ADR", "GNN", "ASH",
    "HIL", "AMB", "BRK", "SZE", "TOR", "KEL", "RLY", "JRD",
    "SPH", "TRN", "CAS", "HAL", "ANG", "OLV", "AND", "BRE",
    "RSN", "RCH", "STF", "NTL", "BRN", "KAT", "LXI", "JLN",
]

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

# Case-insensitive lookup for column names in uploaded CSVs
COL_ALIASES = {c.lower(): c for c in CATEGORIES}


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def build_empty_df() -> pd.DataFrame:
    df = pd.DataFrame(0.0, index=TEAMS, columns=CATEGORIES)
    df.index.name = "Team"
    return df.reset_index()


def parse_number(val) -> float:
    """Parse numeric values including comma-separated strings like '99,999'."""
    if val is None:
        return 0.0
    if isinstance(val, (int, float, np.integer, np.floating)):
        if np.isnan(val) or np.isinf(val):
            return 0.0
        return float(val)
    s = str(val).strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return 0.0
    # Strip thousands separators and spaces
    s = s.replace(",", "").replace(" ", "")
    try:
        return float(s)
    except ValueError:
        return 0.0


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Team" in df.columns:
        df["Team"] = df["Team"].astype(str).str.strip()
    for c in CATEGORIES:
        if c not in df.columns:
            df[c] = 0.0
        else:
            df[c] = df[c].map(parse_number).astype(float)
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


def parse_uploaded_file(uploaded):
    """
    Parse CSV or JSON.
    Returns (canonical_df, file_seasons_or_None, warnings_list).
    """
    raw = uploaded.getvalue()
    warnings = []
    file_seasons = None

    if uploaded.name.lower().endswith(".json"):
        payload = json.loads(raw.decode("utf-8-sig"))
        if isinstance(payload, dict):
            file_seasons = payload.get("seasons")
            rows_data = payload.get("teams") or payload.get("data")
            if isinstance(rows_data, dict):
                loaded = pd.DataFrame.from_dict(rows_data, orient="index").reset_index()
                loaded.rename(columns={"index": "Team"}, inplace=True)
            elif isinstance(rows_data, list):
                loaded = pd.DataFrame(rows_data)
            else:
                raise ValueError("JSON must contain a 'teams' or 'data' list/object.")
        elif isinstance(payload, list):
            loaded = pd.DataFrame(payload)
        else:
            raise ValueError("Unsupported JSON structure.")
    else:
        try:
            loaded = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig", dtype=str)
        except UnicodeDecodeError:
            loaded = pd.read_csv(io.BytesIO(raw), encoding="latin-1", dtype=str)

    # Strip whitespace from column names
    loaded.columns = [str(c).strip() for c in loaded.columns]

    # Find Team column (case-insensitive)
    team_col = None
    for c in loaded.columns:
        if c.lower() == "team":
            team_col = c
            break
    if team_col is None:
        raise ValueError("Missing required 'Team' column.")
    if team_col != "Team":
        loaded.rename(columns={team_col: "Team"}, inplace=True)

    # Map category columns case-insensitively
    rename_map = {}
    for c in loaded.columns:
        if c == "Team":
            continue
        key = c.lower()
        if key in COL_ALIASES:
            rename_map[c] = COL_ALIASES[key]
    loaded.rename(columns=rename_map, inplace=True)

    # Check required category columns exist in header
    missing_cols = [c for c in CATEGORIES if c not in loaded.columns]
    if missing_cols:
        raise ValueError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    # Optional Seasons column
    seasons_col = None
    for c in loaded.columns:
        if c.lower() == "seasons":
            seasons_col = c
            break
    if seasons_col is not None:
        vals = loaded[seasons_col].map(parse_number)
        vals = vals[vals > 0]
        if len(vals) > 0:
            file_seasons = int(vals.iloc[0])

    # Clean team names & numeric fields
    loaded = loaded.copy()
    loaded["Team"] = loaded["Team"].astype(str).str.strip()
    loaded = clean_df(loaded[["Team"] + CATEGORIES])

    # Check missing team rows
    present = set(loaded["Team"])
    missing_teams = [t for t in TEAMS if t not in present]
    if missing_teams:
        warnings.append(
            "Team(s) not in file (filled with 0): " + ", ".join(missing_teams)
        )
        extra = pd.DataFrame(0.0, index=missing_teams, columns=CATEGORIES)
        extra.insert(0, "Team", missing_teams)
        loaded = pd.concat([loaded, extra], ignore_index=True)

    # Drop unknown teams and enforce canonical 32-team order
    loaded = loaded[loaded["Team"].isin(TEAMS)]
    loaded = loaded.set_index("Team").reindex(TEAMS).reset_index()
    loaded = clean_df(loaded)

    return loaded, file_seasons, warnings


def apply_new_data(new_df: pd.DataFrame):
    """Update non-widget state and bump editor version to force a clean render."""
    st.session_state.data = clean_df(new_df).copy()
    st.session_state.editor_version += 1
    st.session_state.confirmed = False


# ------------------------------------------------------------
# Session state (no widget keys touched directly)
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
if "flash_msg" not in st.session_state:
    st.session_state.flash_msg = None


# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------
with st.sidebar:
    st.header("Season Settings")

    seasons_val = st.number_input(
        "Number of seasons (X)",
        min_value=1,
        max_value=1_000_000,
        value=int(st.session_state.seasons),
        step=1,
        key=f"seasons_w_{st.session_state.editor_version}",
    )
    if seasons_val != st.session_state.seasons:
        st.session_state.seasons = int(seasons_val)
        st.session_state.confirmed = False

    st.divider()
    st.header("Category Weights")
    st.caption("Per-season value for each category.")
    for cat in CATEGORIES:
        w_val = st.number_input(
            cat,
            min_value=0.0,
            max_value=20.0,
            value=float(st.session_state.weights[cat]),
            step=0.1,
            key=f"w_{cat}_{st.session_state.editor_version}",
        )
        if w_val != st.session_state.weights[cat]:
            st.session_state.weights[cat] = float(w_val)
            st.session_state.confirmed = False

    st.divider()
    st.header("Save / Load")

    save_df = st.session_state.data.copy()
    save_df.insert(0, "Seasons", int(st.session_state.seasons))
    csv_payload = save_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "💾 Download Save",
        data=csv_payload,
        file_name=f"lct_save_S{int(st.session_state.seasons)}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    uploaded = st.file_uploader(
        "📂 Upload Save (CSV or JSON)",
        type=["csv", "json"],
        key="uploader_file",
    )

    load_clicked = st.button(
        "📥 Load Save",
        type="primary",
        use_container_width=True,
        disabled=(uploaded is None),
    )

    if load_clicked and uploaded is not None:
        try:
            loaded_df, file_seasons, warnings = parse_uploaded_file(uploaded)

            if file_seasons is not None and int(file_seasons) >= 1:
                if st.session_state.seasons == 1:
                    st.session_state.seasons = int(file_seasons)
                    note = f"Seasons set to {file_seasons:,} from file."
                elif int(file_seasons) != st.session_state.seasons:
                    note = (
                        f"File lists {file_seasons:,} seasons; keeping sidebar value "
                        f"({st.session_state.seasons:,}). Adjust sidebar if needed."
                    )
                else:
                    note = f"Seasons ({file_seasons:,}) matches sidebar."
            else:
                note = f"Using sidebar seasons value ({st.session_state.seasons:,})."

            apply_new_data(loaded_df)
            for w in warnings:
                st.warning(w)
            st.session_state.flash_msg = f"✅ Save loaded successfully. {note}"
            st.rerun()
        except Exception as e:
            st.error(f"Could not load file: {e}")

    st.divider()
    if st.button("🧹 Reset all inputs to 0", use_container_width=True):
        apply_new_data(build_empty_df())
        st.session_state.flash_msg = "🧹 All inputs reset to 0."
        st.rerun()

    if st.session_state.flash_msg:
        st.success(st.session_state.flash_msg)
        st.session_state.flash_msg = None


# ------------------------------------------------------------
# Main header
# ------------------------------------------------------------
st.markdown("# 📋 Career Summary")
st.caption(
    "Enter career totals per team. Use the column tools above the table to bulk-fill "
    "or clear columns. All capped columns must read 0 in the countdown row to confirm."
)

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
            f"{c}: entered {totals[c]:,.0f} / capacity {cap:,.0f} (still need {remaining:,.0f})"
        )
    elif remaining < 0:
        over = -remaining
        over_cols.add(c)
        validation_errors.append(
            f"{c}: entered {totals[c]:,.0f} / capacity {cap:,.0f} (OVER by {over:,.0f})"
        )

# ------------------------------------------------------------
# Column Tools (above table)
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
                    updated = st.session_state.data.copy()
                    zero_teams = updated.index[updated[col] == 0].tolist()
                    target_idx = zero_teams if len(zero_teams) > 0 else updated.index.tolist()
                    if len(target_idx) > 0 and rem > 0:
                        base = rem // len(target_idx)
                        extra = rem % len(target_idx)
                        for i, row_i in enumerate(target_idx):
                            updated.at[row_i, col] += base + (1 if i < extra else 0)
                        apply_new_data(updated)
                        st.rerun()
            with c3:
                if st.button(
                    f"🧹 Clear {col}",
                    key=f"clear_{col}",
                    use_container_width=True,
                ):
                    updated = st.session_state.data.copy()
                    updated[col] = 0.0
                    apply_new_data(updated)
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
                    updated = st.session_state.data.copy()
                    updated[col] = 0.0
                    apply_new_data(updated)
                    st.rerun()

# ------------------------------------------------------------
# Status banner
# ------------------------------------------------------------
if not validation_errors:
    st.success("✅ All capped columns are balanced (remaining = 0). Ready to confirm.")
else:
    st.warning(
        f"⚠️ {len(validation_errors)} capped column(s) not balanced. "
        "Adjust values or use Bulk Fill / Clear tools above."
    )

# ------------------------------------------------------------
# Input table (comma-formatted display)
# ------------------------------------------------------------
st.subheader("Inputs")

active_editor_key = f"editor_{st.session_state.editor_version}"
edited = st.data_editor(
    st.session_state.data,
    key=active_editor_key,
    use_container_width=True,
    hide_index=True,
    num_rows="fixed",
    column_config={
        "Team": st.column_config.TextColumn("Team", disabled=True, pinned=True),
        **{
            c: st.column_config.NumberColumn(c, min_value=0.0, format="%,.0f")
            for c in CATEGORIES
        },
    },
)

cleaned_edited = clean_df(edited)
if not cleaned_edited.equals(st.session_state.data):
    st.session_state.data = cleaned_edited
    st.session_state.confirmed = False

# Re-read after edit
df = st.session_state.data
totals = df[CATEGORIES].sum(numeric_only=True)

# ------------------------------------------------------------
# Countdown / Balance row (comma-formatted)
# ------------------------------------------------------------
st.markdown("**Countdown / Balance**")

display_bottom = {"Team": "Remaining / Total"}
for c in CAPPED_COLS:
    cap = X * CAP_MULTIPLIERS[c]
    remaining = cap - totals[c]
    if remaining > 0:
        display_bottom[c] = f"{remaining:,.0f}"
    elif remaining < 0:
        display_bottom[c] = f"+{-remaining:,.0f} over"
    else:
        display_bottom[c] = "0"
for c in UNCAPPPED_COLS:
    display_bottom[c] = f"{totals[c]:,.0f}"

bottom_df = pd.DataFrame([display_bottom])


def style_bottom(row):
    styles = {"Team": "font-weight:bold;color:#e5e7eb;"}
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
# Confirm Entries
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
                c: st.column_config.NumberColumn(c, format="%,.0f")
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
