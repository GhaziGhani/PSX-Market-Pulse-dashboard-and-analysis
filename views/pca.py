"""Risk factors: PCA of daily returns - eigenvalues, eigenvectors and the transformed data."""

from __future__ import annotations

from datetime import date, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ui
from analysis import build_equal_weight_index
from pca import PCAResult, pca_from_frames

ui.page_header(
    "Risk factors (PCA)",
    "Principal component analysis of daily returns: the eigenvalues and eigenvectors of the "
    "correlation matrix, and every day's returns transformed onto those components.",
    eyebrow="Analytics",
)

WINDOWS = {"3M": 91, "6M": 182, "1Y": 365, "3Y": 3 * 365, "5Y": 5 * 365, "10Y": 3652}
SHORT = {"SMALL_CAP_IDX": "Small-cap idx"}

catalog, names, labels = ui.catalog_maps()
etf_list = catalog[catalog["is_etf"].fillna(False)]["symbol"].tolist()
stock_list = catalog[~catalog["is_etf"].fillna(False)]["symbol"].tolist()
st.session_state.setdefault("sel_etfs", [s for s in ui.DEFAULT_ETFS if s in etf_list])
st.session_state.setdefault("sel_stocks", [s for s in ui.DEFAULT_STOCKS if s in stock_list])
st.session_state.setdefault("sel_small_cap", True)
st.session_state.setdefault("pca_window", "1Y")
st.session_state.setdefault("pca_std", True)

with st.container(border=True):
    a, b = st.columns(2)
    a.multiselect("ETFs", etf_list, key="sel_etfs", max_selections=ui.MAX_SERIES - 1,
                  format_func=lambda s: labels.get(s, s), placeholder="Choose ETFs")
    b.multiselect("Stocks", stock_list, key="sel_stocks", max_selections=ui.MAX_SERIES,
                  format_func=lambda s: labels.get(s, s), placeholder="Choose stocks")
    w, t1, t2 = st.columns([2.2, 1, 1.2], vertical_alignment="center")
    w.segmented_control("Window", list(WINDOWS), key="pca_window", label_visibility="collapsed")
    t1.toggle("Small-cap index", key="sel_small_cap")
    t2.toggle("Standardise returns", key="pca_std",
              help="On: PCA of the correlation matrix, so every asset counts equally. "
                   "Off: PCA of the covariance matrix, so more volatile assets weigh more.")

etfs, stocks = st.session_state["sel_etfs"], st.session_state["sel_stocks"]
small = st.session_state["sel_small_cap"]
standardize = st.session_state["pca_std"]
window = st.session_state.get("pca_window") or "1Y"
end = date.today()
start = end - timedelta(days=WINDOWS[window])

needed = list(dict.fromkeys(etfs + stocks + (ui.SMALL_CAP_BASKET if small else [])))
with st.spinner(f"Loading {len(needed)} symbols…"):
    raw = ui.load_history(tuple(needed), start.isoformat(), end.isoformat(), ui.bust())

frames = {s: raw[s] for s in etfs + stocks if s in raw and len(raw[s]) >= 2}
if small:
    basket = {s: raw[s] for s in ui.SMALL_CAP_BASKET if s in raw and len(raw[s]) >= 2}
    if basket:
        frames["SMALL_CAP_IDX"] = build_equal_weight_index(basket)

if len(frames) < 2:
    st.info("Choose at least two assets for PCA.")
    st.stop()


@st.cache_data(show_spinner=False)
def _pca(key: tuple, _frames: dict[str, pd.DataFrame], standardize: bool) -> PCAResult:
    return pca_from_frames(_frames, standardize=standardize)


try:
    res = _pca((tuple(frames), str(start), str(end), ui.bust()), frames, standardize)
except ValueError as exc:
    st.warning(str(exc))
    st.stop()

p = len(res.assets)
cum = res.explained.cumsum()
k90 = res.components_for(0.9)
pc1 = res.loadings["PC1"]
same_sign = bool((pc1 > 0).all() or (pc1 < 0).all())

k1, k2, k3, k4 = st.columns(4)
k1.metric("PC1 explains", ui.fmt_pct(res.explained["PC1"] * 100, 1),
          "market factor" if same_sign else "mixed-sign loadings",
          delta_color="off", delta_arrow="off", border=True)
k2.metric("Components for 90%", f"{k90} of {p}", f"together {cum.iloc[k90 - 1] * 100:.1f}%",
          delta_color="off", delta_arrow="off", border=True)
k3.metric("Largest eigenvalue", f"{res.eigenvalues['PC1']:.2f}",
          f"average = {1.0 if standardize else res.eigenvalues.mean():.2f}",
          delta_color="off", delta_arrow="off", border=True,
          help="With standardised returns the eigenvalues sum to the number of assets, so an "
               "eigenvalue above 1 means the component explains more than a single asset would.")
k4.metric("Common trading days", f"{res.n_obs}", f"{res.start:%d %b %y} → {res.end:%d %b %y}",
          delta_color="off", delta_arrow="off", border=True)

show_k = st.slider("Components to show", 2, p, min(4, p), key="pca_k")
pcs = [f"PC{i + 1}" for i in range(show_k)]

# --- Eigenvalues: scree plot -------------------------------------------------------
left, right = st.columns([1, 1], gap="large")
with left:
    scree = pd.DataFrame({
        "pc": res.eigenvalues.index,
        "order": range(1, p + 1),
        "eigenvalue": res.eigenvalues.to_numpy(),
        "Explained": res.explained.to_numpy() * 100,
        "Cumulative": cum.to_numpy() * 100,
    })
    base = alt.Chart(scree, title="Eigenvalues — variance explained by each component")
    x = alt.X("pc:N", sort=list(scree["pc"]), title=None, axis=alt.Axis(labelAngle=0))
    series = alt.Scale(domain=["Each component", "Cumulative"], range=[ui.SERIES[0], ui.SERIES[1]])
    bars = base.transform_calculate(kind="'Each component'").mark_bar(cornerRadiusEnd=4).encode(
        x=x, y=alt.Y("Explained:Q", title="Variance explained (%)", scale=alt.Scale(domain=[0, 105])),
        color=alt.Color("kind:N", scale=series, title=None),
        tooltip=[alt.Tooltip("pc:N", title="Component"), alt.Tooltip("eigenvalue:Q", title="Eigenvalue", format=".3f"),
                 alt.Tooltip("Explained:Q", title="Explained %", format=".1f"),
                 alt.Tooltip("Cumulative:Q", title="Cumulative %", format=".1f")])
    line = base.transform_calculate(kind="'Cumulative'").mark_line(
        point=alt.OverlayMarkDef(size=60, filled=True)).encode(
        x=x, y="Cumulative:Q", color=alt.Color("kind:N", scale=series, title=None),
        tooltip=[alt.Tooltip("pc:N", title="Up to"), alt.Tooltip("Cumulative:Q", title="Cumulative %", format=".1f")])
    bar_lbl = base.mark_text(dy=-8, fontSize=11, color=ui.TEXT).encode(
        x=x, y="Explained:Q", text=alt.Text("Explained:Q", format=".1f"))
    bar_lbl = bar_lbl.transform_filter(alt.datum.order > 1)  # PC1's label would sit on the cumulative line
    pc1_lbl = base.transform_filter(alt.datum.order == 1).mark_text(
        dy=14, fontSize=11, fontWeight=600, color="#ffffff").encode(x=x, y="Explained:Q",
                                                                    text=alt.Text("Explained:Q", format=".1f"))
    ui.chart((bars + bar_lbl + pc1_lbl + line).properties(height=320))

# --- Eigenvectors: loadings heatmap -----------------------------------------------
with right:
    load = res.loadings[pcs].copy()
    load.index = [SHORT.get(a, a) for a in load.index]
    long = load.reset_index(names="asset").melt("asset", var_name="pc", value_name="loading")
    m = float(np.abs(long["loading"]).max()) or 1.0
    heat = alt.Chart(long, title="Eigenvectors — how much each asset loads on each component")
    cells = heat.mark_rect(stroke=ui.SURFACE, strokeWidth=2, cornerRadius=3).encode(
        x=alt.X("pc:N", sort=pcs, title=None, axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("asset:N", sort=list(load.index), title=None),
        color=alt.Color("loading:Q", title="Loading",
                        scale=alt.Scale(domain=[-m, 0, m], range=["#dc3c3d", "#efefef", "#1b64be"]),
                        legend=alt.Legend(orient="right", gradientLength=160)),
        tooltip=[alt.Tooltip("asset:N", title="Asset"), alt.Tooltip("pc:N", title="Component"),
                 alt.Tooltip("loading:Q", title="Loading", format="+.3f")],
    )
    text = heat.mark_text(fontSize=11).encode(
        x=alt.X("pc:N", sort=pcs), y=alt.Y("asset:N", sort=list(load.index)),
        text=alt.Text("loading:Q", format="+.2f"),
        color=alt.condition(f"abs(datum.loading) > {0.55 * m}", alt.value("#ffffff"), alt.value(ui.TEXT)),
    )
    ui.chart((cells + text).properties(height=max(240, 30 * p)))

st.caption("Read the loadings across a row to see which components drive an asset, or down a column to "
           "see what a component represents. Blue = moves with the component, red = against it.")

# --- Transformed data ---------------------------------------------------------------
st.subheader("Transformed data — returns projected onto the components")
c1, c2 = st.columns([3, 2], gap="large")
with c1:
    top3 = pcs[:3]
    path = res.scores[top3].cumsum().reset_index(names="date").melt("date", var_name="pc", value_name="value")
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(path, title="Component scores over time (cumulative)")
    enc_color = alt.Color("pc:N", title=None, scale=ui.color_scale(top3), sort=top3)
    lines = base.mark_line().encode(x=alt.X("date:T", title=None),
                                    y=alt.Y("value:Q", title="Cumulative score"), color=enc_color)
    pts = base.mark_point(size=60).encode(
        x="date:T", y="value:Q", color=enc_color,
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("pc:N", title="Component"),
                 alt.Tooltip("value:Q", title="Cumulative score", format=".2f")]).add_params(hover)
    rule = base.mark_rule(color="#b5bac1").encode(x="date:T").transform_filter(hover)
    ui.chart((lines + rule + pts).properties(height=320))
    st.caption("Each day's returns, transformed by the eigenvectors (scores = X · V) and added up. "
               "PC1 tracks the shared market move; later components are moves the market factor doesn't explain.")
with c2:
    bp = res.loadings[["PC1", "PC2"]].reset_index(names="asset")
    bp["label"] = bp["asset"].map(lambda a: SHORT.get(a, a))
    # Label only the assets that stand apart from the pack; hover identifies every dot.
    spread = np.hypot(bp["PC1"] - bp["PC1"].median(), bp["PC2"] - bp["PC2"].median())
    bp["show"] = spread.rank(ascending=False, method="first") <= 3
    pad_x = (bp["PC1"].max() - bp["PC1"].min()) * 0.1 + 0.02
    x_dom = [min(0.0, bp["PC1"].min()) - pad_x, bp["PC1"].max() + 3 * pad_x]
    base = alt.Chart(bp, title="Assets in component space (PC1 vs PC2 loadings)")
    zero_x = alt.Chart(pd.DataFrame({"v": [0]})).mark_rule(color="#d0d4d9").encode(x="v:Q")
    zero_y = alt.Chart(pd.DataFrame({"v": [0]})).mark_rule(color="#d0d4d9").encode(y="v:Q")
    x_enc = alt.X("PC1:Q", title=f"PC1 loading ({res.explained['PC1'] * 100:.0f}%)",
                  scale=alt.Scale(domain=x_dom, nice=False))
    y_enc = alt.Y("PC2:Q", title=f"PC2 loading ({res.explained['PC2'] * 100:.0f}%)")
    dots = base.mark_point(filled=True, size=110, color=ui.SERIES[6], opacity=0.9,
                           stroke=ui.SURFACE, strokeWidth=2).encode(
        x=x_enc, y=y_enc,
        tooltip=[alt.Tooltip("asset:N", title="Asset"), alt.Tooltip("PC1:Q", format="+.3f"),
                 alt.Tooltip("PC2:Q", format="+.3f")])
    lbl = base.transform_filter(alt.datum.show).mark_text(align="left", dx=9, fontSize=11, color=ui.TEXT).encode(
        x=x_enc, y=y_enc, text="label:N")
    ui.chart((zero_x + zero_y + dots + lbl).properties(height=320).interactive())
    st.caption("Assets close together behave alike; PC2 often splits sectors or fund styles. "
               "The most distinct assets are labelled; hover any dot, scroll to zoom.")

# --- Tables ---------------------------------------------------------------------------
st.subheader("Eigenvalues and eigenvectors")
t1, t2 = st.columns([1, 2], gap="large")
with t1:
    eig = pd.DataFrame({
        "Component": res.eigenvalues.index,
        "Eigenvalue": res.eigenvalues.to_numpy(),
        "Explained": res.explained.to_numpy() * 100,
        "Cumulative": cum.to_numpy() * 100,
    })
    st.dataframe(eig, hide_index=True, width="stretch", column_config={
        "Eigenvalue": st.column_config.NumberColumn(format="%.4f"),
        "Explained": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
        "Cumulative": st.column_config.NumberColumn(format="%.1f%%"),
    })
with t2:
    vec = res.loadings.copy()
    vec.insert(0, "Name", [names.get(a, a) for a in vec.index])
    st.dataframe(vec.reset_index(names="Asset"), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%+.3f") for c in res.loadings.columns}
                 | {"Asset": st.column_config.TextColumn(pinned=True)})

scores_out = res.scores.copy()
scores_out.index = scores_out.index.strftime("%Y-%m-%d")
d1, d2, _ = st.columns([1, 1, 2])
d1.download_button("Download scores (CSV)", scores_out.to_csv(index_label="date"),
                   file_name="pca_scores.csv", mime="text/csv", icon=":material/download:", width="stretch")
d2.download_button("Download eigenvectors (CSV)", res.loadings.to_csv(index_label="asset"),
                   file_name="pca_eigenvectors.csv", mime="text/csv", icon=":material/download:", width="stretch")

with st.expander("How the PCA is calculated"):
    matrix = "correlation" if standardize else "covariance"
    st.markdown(
        f"""
1. **Returns matrix** — daily % returns of the {p} assets on the {res.n_obs} trading days they all traded: *R* ({res.n_obs} × {p}).
2. **Centre{' and standardise' if standardize else ''}** — subtract each asset's mean{' and divide by its standard deviation' if standardize else ''}: *X*.
3. **{matrix.capitalize()} matrix** — *C* = *Xᵀ X* / (n − 1), a {p} × {p} symmetric matrix.
4. **Eigen-decomposition** — solve *C v = λ v* with `numpy.linalg.eigh`; sort by eigenvalue, largest first.
   Each eigenvalue λ is the variance a component captures; its eigenvector *v* holds the asset loadings.
   Eigenvectors are only defined up to sign, so each is flipped to make its loadings sum positive.
5. **Transform** — scores *S = X V*: every day's returns expressed in component coordinates.
   Score columns are uncorrelated and each has variance λ. *X = S Vᵀ* rebuilds the original data exactly.
"""
    )
    corr = res.covariance.copy()
    corr.index = corr.columns = [SHORT.get(a, a) for a in corr.index]
    st.markdown(f"**{matrix.capitalize()} matrix *C***")
    st.dataframe(corr.style.format("{:.3f}").background_gradient(cmap="Blues", axis=None), width="stretch")
