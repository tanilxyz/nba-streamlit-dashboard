import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy import stats

# -----------------------------
# Page setup
# -----------------------------
st.set_page_config(
    page_title="NBA Player Analytics",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# CSS for a better look
# -----------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
    }
    .hero {
        padding: 1.2rem 1.4rem;
        border-radius: 20px;
        background: linear-gradient(90deg, rgba(108,99,255,0.18), rgba(0,0,0,0));
        border: 1px solid rgba(255,255,255,0.08);
        margin-bottom: 1rem;
    }
    .hero h1 {
        margin-bottom: 0.25rem;
    }
    .subtle {
        color: #B8C1CC;
        font-size: 0.95rem;
    }
    .card {
        padding: 1rem 1rem;
        border-radius: 18px;
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 4px 18px rgba(0,0,0,0.12);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Helpers
# -----------------------------
def find_col(df, candidates):
    """Return first existing column name from a list of possible names."""
    cols = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in cols:
            return cols[c.lower()]
    return None

def safe_numeric(df, col):
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_csv("C:/Users/tanil/Downloads/DAL-Dash/nba_cleaned.csv")

    # Clean column names a bit
    df.columns = [c.strip() for c in df.columns]

    # Common numeric columns in this dataset
    numeric_candidates = [
        "age", "player_height", "player_weight", "gp",
        "pts", "reb", "ast", "net_rating",
        "oreb_pct", "dreb_pct", "usg_pct", "ts_pct", "ast_pct",
        "blk_pct", "stl_pct", "tov_pct", "min"
    ]
    for col in numeric_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Season sorting support
    if "season_start" not in df.columns:
        season_col = find_col(df, ["season"])
        if season_col is not None:
            df["season_label"] = df[season_col].astype(str)
            df["season_start"] = pd.to_numeric(
                df["season_label"].str.extract(r"(\d{4})")[0],
                errors="coerce"
            )

    # Convenience aliases
    player_col = find_col(df, ["player_name", "player"])
    team_col = find_col(df, ["team_abbreviation", "team"])
    pos_col = find_col(df, ["player_position", "position", "pos"])

    if player_col is not None and player_col != "player_name":
        df = df.rename(columns={player_col: "player_name"})
    if team_col is not None and team_col != "team_abbreviation":
        df = df.rename(columns={team_col: "team_abbreviation"})
    if pos_col is not None and pos_col != "position":
        df = df.rename(columns={pos_col: "position"})

    return df.drop_duplicates()

def kpi_card(label, value, delta=None):
    if delta is None:
        st.metric(label, value)
    else:
        st.metric(label, value, delta)

def fmt_num(x, digits=2):
    if pd.isna(x):
        return "—"
    if isinstance(x, (int, np.integer)):
        return f"{x}"
    return f"{x:.{digits}f}"

def get_filtered_df(df, team=None, season_range=None, position=None, min_gp=None):
    out = df.copy()

    if team and "team_abbreviation" in out.columns:
        out = out[out["team_abbreviation"] == team]

    if season_range and "season_start" in out.columns:
        start, end = season_range
        out = out[(out["season_start"] >= start) & (out["season_start"] <= end)]

    if position and "position" in out.columns:
        out = out[out["position"] == position]

    if min_gp is not None and "gp" in out.columns:
        out = out[out["gp"] >= min_gp]

    return out

def random_sample(df, n, seed=42):
    n = min(n, len(df))
    return df.sample(n=n, random_state=seed)

def systematic_sample(df, n):
    n = min(n, len(df))
    step = max(1, len(df) // n)
    return df.iloc[::step].head(n).copy()

def stratified_sample_by_team(df, n, seed=42):
    if "team_abbreviation" not in df.columns:
        return random_sample(df, n, seed=seed)

    total = len(df)
    parts = []
    for team, grp in df.groupby("team_abbreviation"):
        n_team = max(1, int(round((len(grp) / total) * n)))
        n_team = min(n_team, len(grp))
        parts.append(grp.sample(n=n_team, random_state=seed))
    out = pd.concat(parts, ignore_index=True)
    if len(out) > n:
        out = out.sample(n=n, random_state=seed)
    return out

# -----------------------------
# Header
# -----------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🏀 NBA Player Analytics Dashboard</h1>
        <div class="subtle">Interactive Streamlit dashboard for NBA Statistics.</div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Load data
# -----------------------------
st.sidebar.header("Data")
uploaded_file = st.sidebar.file_uploader("Upload NBA CSV", type=["csv"])

df = load_data(uploaded_file)

if df.empty:
    st.error("No data found.")
    st.stop()

# Column detection
team_col = "team_abbreviation" if "team_abbreviation" in df.columns else None
player_col = "player_name" if "player_name" in df.columns else None
season_col = "season_start" if "season_start" in df.columns else None
pos_col = "position" if "position" in df.columns else None

# -----------------------------
# Sidebar filters
# -----------------------------
st.sidebar.header("Filters")

team = None
if team_col:
    teams = sorted(df[team_col].dropna().astype(str).unique().tolist())
    team = st.sidebar.selectbox("Team", ["All"] + teams)
    team = None if team == "All" else team

position = None
if pos_col:
    positions = sorted(df[pos_col].dropna().astype(str).unique().tolist())
    position = st.sidebar.selectbox("Position", ["All"] + positions)
    position = None if position == "All" else position

season_range = None
if season_col and df[season_col].notna().any():
    min_season = int(df[season_col].min())
    max_season = int(df[season_col].max())
    season_range = st.sidebar.slider(
        "Season range",
        min_value=min_season,
        max_value=max_season,
        value=(min_season, max_season)
    )

min_gp = 0
if "gp" in df.columns:
    min_gp = st.sidebar.slider("Minimum games played", 0, int(df["gp"].max()), 0)

filtered = get_filtered_df(df, team=team, season_range=season_range, position=position, min_gp=min_gp)

# -----------------------------
# Top KPI row
# -----------------------------
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    kpi_card("Players", f"{len(filtered):,}")
with c2:
    kpi_card("Avg Points", fmt_num(filtered["pts"].mean()) if "pts" in filtered.columns else "—")
with c3:
    kpi_card("Avg Rebounds", fmt_num(filtered["reb"].mean()) if "reb" in filtered.columns else "—")
with c4:
    kpi_card("Avg Assists", fmt_num(filtered["ast"].mean()) if "ast" in filtered.columns else "—")
with c5:
    kpi_card("Avg Net Rating", fmt_num(filtered["net_rating"].mean()) if "net_rating" in filtered.columns else "—")

st.markdown("---")

# -----------------------------
# Tabs
# -----------------------------
tabs = st.tabs([
    "Overview",
    "Box Plot",
    "Regression",
    "Sampling",
    "Clustering",
    "Probability & Inference",
    "Time Series"
])

# =========================================================
# Overview
# =========================================================
with tabs[0]:
    left, right = st.columns([1.1, 0.9])

    with left:
        st.subheader("Dataset snapshot")
        show_cols = [c for c in ["player_name", "team_abbreviation", "season_start", "pts", "reb", "ast", "net_rating", "gp"] if c in filtered.columns]
        st.dataframe(
            filtered[show_cols].head(20),
            use_container_width=True,
            hide_index=True
        )

    with right:
        st.subheader("Quick insights")
        if "pts" in filtered.columns:
            season_pts = filtered.dropna(subset=["season_start"]).groupby("season_start", as_index=False)["pts"].mean()
            fig = px.line(season_pts, x="season_start", y="pts", markers=True, title="Average Points by Season")
            fig.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        if "pts" in filtered.columns and "reb" in filtered.columns and "ast" in filtered.columns:
            fig = px.scatter(
                filtered,
                x="reb",
                y="pts",
                color="ast" if "ast" in filtered.columns else None,
                hover_name="player_name" if "player_name" in filtered.columns else None,
                title="Points vs Rebounds"
            )
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        if "net_rating" in filtered.columns:
            fig = px.histogram(filtered, x="net_rating", nbins=30, title="Net Rating Distribution")
            st.plotly_chart(fig, use_container_width=True)

# =========================================================
# Box Plot
# =========================================================
with tabs[1]:
    st.subheader("Box Plot")
    left, right = st.columns([0.35, 0.65])

    numeric_options = [c for c in ["pts", "reb", "ast", "net_rating", "age", "player_height", "player_weight", "gp"] if c in filtered.columns]
    cat_options = [c for c in ["season_start", "team_abbreviation", "position"] if c in filtered.columns]

    with left:
        box_y = st.selectbox("Value column", numeric_options, index=0 if numeric_options else None)
        box_cat = st.selectbox("Category", cat_options, index=0 if cat_options else None)
        show_points = st.checkbox("Show all points", value=False)

    with right:
        if box_y and box_cat:
            plot_df = filtered[[box_cat, box_y]].dropna().copy()
            if box_cat == "season_start":
                plot_df[box_cat] = plot_df[box_cat].astype(int).astype(str)

            fig = px.box(
                plot_df,
                x=box_cat,
                y=box_y,
                points="all" if show_points else "outliers",
                title=f"Box Plot of {box_y} by {box_cat}"
            )
            fig.update_layout(height=560)
            st.plotly_chart(fig, use_container_width=True)

# =========================================================
# Regression
# =========================================================
with tabs[2]:
    st.subheader("Linear Regression")
    left, right = st.columns([0.3, 0.7])

    numeric_cols = [c for c in ["reb", "ast", "net_rating", "age", "player_height", "player_weight", "gp"] if c in filtered.columns]
    if "pts" not in filtered.columns or len(numeric_cols) == 0:
        st.warning("Not enough numeric columns for regression.")
    else:
        with left:
            x_col = st.selectbox("Predictor (X)", numeric_cols, index=0)
            y_col = st.selectbox("Target (Y)", ["pts"], index=0)
            regression_limit = st.slider("Max rows used", 100, min(5000, len(filtered)), min(1000, len(filtered)))
        reg_df = filtered[[x_col, y_col]].dropna().head(regression_limit).copy()

        if len(reg_df) < 5 or reg_df[x_col].nunique() < 2:
            st.warning("Not enough variation in the selected field.")
        else:
            x = reg_df[x_col].values
            y = reg_df[y_col].values

            slope, intercept = np.polyfit(x, y, 1)
            y_pred = slope * x + intercept
            r2 = 1 - ((y - y_pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            corr = np.corrcoef(x, y)[0, 1]

            m1, m2, m3 = st.columns(3)
            with m1:
                kpi_card("Slope", fmt_num(slope, 4))
            with m2:
                kpi_card("Intercept", fmt_num(intercept, 4))
            with m3:
                kpi_card("R²", fmt_num(r2, 4))

            with right:
                fig = px.scatter(reg_df, x=x_col, y=y_col, title=f"{y_col} vs {x_col}")
                x_line = np.linspace(reg_df[x_col].min(), reg_df[x_col].max(), 100)
                y_line = slope * x_line + intercept
                fig.add_trace(go.Scatter(x=x_line, y=y_line, mode="lines", name="Fit"))
                fig.update_layout(height=520)
                st.plotly_chart(fig, use_container_width=True)

            st.info(f"Correlation between {x_col} and {y_col}: {fmt_num(corr, 4)}")

# =========================================================
# Sampling
# =========================================================
with tabs[3]:
    st.subheader("Sampling Techniques")
    sample_n = st.slider("Sample size", 25, min(500, len(filtered)), min(200, len(filtered)))

    c1, c2, c3 = st.columns(3)
    rnd = random_sample(filtered, sample_n)
    sys = systematic_sample(filtered, sample_n)
    strat = stratified_sample_by_team(filtered, sample_n)

    with c1:
        st.markdown("**Random Sample**")
        st.dataframe(rnd.head(10), use_container_width=True, hide_index=True)
    with c2:
        st.markdown("**Systematic Sample**")
        st.dataframe(sys.head(10), use_container_width=True, hide_index=True)
    with c3:
        st.markdown("**Stratified Sample**")
        st.dataframe(strat.head(10), use_container_width=True, hide_index=True)

    metric_col = "pts" if "pts" in filtered.columns else None
    if metric_col:
        compare = pd.DataFrame({
            "Group": ["Population", "Random", "Systematic", "Stratified"],
            "Average Points": [
                filtered[metric_col].mean(),
                rnd[metric_col].mean(),
                sys[metric_col].mean(),
                strat[metric_col].mean()
            ]
        })
        fig = px.bar(compare, x="Group", y="Average Points", title="Population vs Sample Means")
        st.plotly_chart(fig, use_container_width=True)

# =========================================================
# Clustering
# =========================================================
with tabs[4]:
    st.subheader("Clustering")
    cluster_features = [c for c in ["pts", "reb", "ast", "net_rating", "age", "player_height", "player_weight", "gp"] if c in filtered.columns]
    chosen_features = st.multiselect(
        "Choose features",
        cluster_features,
        default=[c for c in ["pts", "reb", "ast", "net_rating"] if c in cluster_features]
    )
    k = st.slider("Number of clusters", 2, 8, 4)

    if len(chosen_features) < 2:
        st.warning("Choose at least 2 features.")
    else:
        cluster_df = filtered.dropna(subset=chosen_features).copy()
        if len(cluster_df) < k:
            st.warning("Not enough rows for clustering.")
        else:
            X = cluster_df[chosen_features].values
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)

            model = KMeans(n_clusters=k, random_state=42, n_init=10)
            cluster_df["cluster"] = model.fit_predict(Xs)

            centroids = pd.DataFrame(
                scaler.inverse_transform(model.cluster_centers_),
                columns=chosen_features
            )
            centroids["cluster"] = centroids.index

            # PCA for 2D view
            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(Xs)
            cluster_df["pc1"] = coords[:, 0]
            cluster_df["pc2"] = coords[:, 1]

            left, right = st.columns([0.7, 0.3])
            with left:
                fig = px.scatter(
                    cluster_df,
                    x="pc1",
                    y="pc2",
                    color=cluster_df["cluster"].astype(str),
                    hover_name="player_name" if "player_name" in cluster_df.columns else None,
                    title="Player Clusters (PCA Projection)"
                )
                st.plotly_chart(fig, use_container_width=True)

            with right:
                st.markdown("**Cluster centroids**")
                st.dataframe(centroids, use_container_width=True, hide_index=True)

                st.markdown("**Cluster counts**")
                counts = cluster_df["cluster"].value_counts().sort_index().reset_index()
                counts.columns = ["cluster", "count"]
                st.dataframe(counts, use_container_width=True, hide_index=True)

# =========================================================
# Probability & Inference
# =========================================================
with tabs[5]:
    st.subheader("Probability Distribution and Statistical Inference")

    prob_cols = [c for c in ["pts", "reb", "ast", "net_rating", "age", "player_height", "player_weight", "gp"] if c in filtered.columns]
    if not prob_cols:
        st.warning("No numeric columns available.")
    else:
        left, right = st.columns([0.35, 0.65])

        with left:
            var = st.selectbox("Variable", prob_cols, index=0)
            benchmark = st.number_input("Hypothesized mean", value=float(filtered[var].dropna().mean()) if filtered[var].notna().any() else 0.0)
            sample_cap = st.slider("Sample cap for inference", 50, min(1000, len(filtered)), min(500, len(filtered)))

        series = filtered[var].dropna().sample(n=min(sample_cap, filtered[var].dropna().shape[0]), random_state=42)

        mean = series.mean()
        sd = series.std(ddof=1)
        varr = series.var(ddof=1)
        med = series.median()
        skew = series.skew()
        kurt = series.kurt()

        se = sd / np.sqrt(len(series))
        ci_low = mean - 1.96 * se
        ci_high = mean + 1.96 * se

        t_stat, p_val = stats.ttest_1samp(series, popmean=benchmark)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            kpi_card("Mean", fmt_num(mean))
        with m2:
            kpi_card("Std Dev", fmt_num(sd))
        with m3:
            kpi_card("Skewness", fmt_num(skew))
        with m4:
            kpi_card("Kurtosis", fmt_num(kurt))

        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(series.to_frame(name=var), x=var, nbins=30, title=f"Distribution of {var}")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown("**Inference summary**")
            st.write(
                f"Sample mean: **{mean:.3f}**  \n"
                f"95% CI: **[{ci_low:.3f}, {ci_high:.3f}]**  \n"
                f"t-statistic vs {benchmark:.3f}: **{t_stat:.3f}**  \n"
                f"p-value: **{p_val:.5f}**"
            )
            if p_val < 0.05:
                st.success("Result is statistically significant at the 5% level.")
            else:
                st.info("Result is not statistically significant at the 5% level.")

# =========================================================
# Time Series
# =========================================================
with tabs[6]:
    st.subheader("Time Series Analysis")

    if "season_start" not in filtered.columns:
        st.warning("No season column found.")
    else:
        ts_cols = [c for c in ["pts", "reb", "ast", "net_rating", "gp"] if c in filtered.columns]
        if not ts_cols:
            st.warning("No numeric time-series columns available.")
        else:
            ts_metric = st.selectbox("Metric", ts_cols, index=0)
            ts = filtered.dropna(subset=["season_start"]).groupby("season_start", as_index=False)[ts_metric].mean()
            ts = ts.sort_values("season_start")
            ts["rolling_3"] = ts[ts_metric].rolling(3, min_periods=1).mean()

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=ts["season_start"], y=ts[ts_metric],
                mode="lines+markers", name="Season Avg"
            ))
            fig.add_trace(go.Scatter(
                x=ts["season_start"], y=ts["rolling_3"],
                mode="lines", name="3-season rolling average"
            ))
            fig.update_layout(
                title=f"Average {ts_metric} by Season",
                xaxis_title="Season Start Year",
                yaxis_title=ts_metric,
                height=520
            )
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(ts, use_container_width=True, hide_index=True)

# -----------------------------
# Download section
# -----------------------------
st.markdown("---")
st.subheader("Downloads")

dl1, dl2 = st.columns(2)
with dl1:
    st.download_button(
        "Download filtered data as CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="nba_filtered.csv",
        mime="text/csv"
    )
with dl2:
    st.download_button(
        "Download original cleaned data",
        df.to_csv(index=False).encode("utf-8"),
        file_name="nba_cleaned_export.csv",
        mime="text/csv"
    )