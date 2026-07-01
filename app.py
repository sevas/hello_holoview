"""Hypercube Explorer — `pixi run serve` to launch."""
import numpy as np
import xarray as xr
import holoviews as hv
import panel as pn
import plotly.graph_objects as go

hv.extension("bokeh")
pn.extension("plotly", sizing_mode="stretch_width")

ds = xr.open_zarr("data/hypercube.zarr")

SWEEP_DIMS = ["time", "laser_power", "scan_speed", "focus_depth", "filter_id"]
DIM_COORDS = {d: list(ds.coords[d].values) for d in SWEEP_DIMS}

# ponytail: 3×3 cap keeps render time <1 s on commodity hardware;
#           raise MAX_BATCH when holoviews NdLayout perf allows it
MAX_BATCH = 3

BOUNDS = (
    float(ds.coords["x"].min()), float(ds.coords["y"].min()),
    float(ds.coords["x"].max()), float(ds.coords["y"].max()),
)

# ── Widgets ──────────────────────────────────────────────────────────────────
sequence_dim_w = pn.widgets.Select(
    name="Sequence axis", options=SWEEP_DIMS, value="time", width=160,
)
batch_row_w = pn.widgets.Select(
    name="Batch rows", options=["none"] + SWEEP_DIMS, value="laser_power", width=160,
)
batch_col_w = pn.widgets.Select(
    name="Batch cols", options=["none"] + SWEEP_DIMS, value="scan_speed", width=160,
)
sequence_slider = pn.widgets.DiscreteSlider(
    name="time", options=DIM_COORDS["time"], value=DIM_COORDS["time"][0], width=260,
)
fixed_selectors = {
    d: pn.widgets.Select(name=d, options=DIM_COORDS[d], value=DIM_COORDS[d][0], width=150)
    for d in SWEEP_DIMS
}


def _on_seq_change(event) -> None:
    coords = DIM_COORDS[event.new]
    sequence_slider.options = list(coords)
    sequence_slider.value = coords[0]
    sequence_slider.name = event.new


sequence_dim_w.param.watch(_on_seq_change, "value")

# ── Helpers ───────────────────────────────────────────────────────────────────
def _has_conflict(seq_dim: str, brow_dim: str, bcol_dim: str) -> bool:
    active = [seq_dim] + [d for d in (brow_dim, bcol_dim) if d != "none"]
    return len(active) != len(set(active))


def _extract_roles(seq_dim, brow_dim, bcol_dim, fkw: dict):
    brow = brow_dim if brow_dim != "none" else None
    bcol = bcol_dim if bcol_dim != "none" else None
    active = {seq_dim} | ({brow} if brow else set()) | ({bcol} if bcol else set())
    fixed = {d: fkw[f"f_{d}"] for d in SWEEP_DIMS if d not in active}
    return brow, bcol, fixed


def _batch_combos(brow, bcol):
    rows = DIM_COORDS[brow][:MAX_BATCH] if brow else [None]
    cols = DIM_COORDS[bcol][:MAX_BATCH] if bcol else [None]
    return [(rv, cv) for rv in rows for cv in cols], len(cols)


def _cell_key(brow, rv, bcol, cv) -> str:
    parts = [f"{brow}={rv}" for brow, rv in ((brow, rv), (bcol, cv)) if rv is not None]
    return " | ".join(parts) if parts else "all"


_WARN = pn.pane.Alert("⚠️ Duplicate dimension in roles — adjust axis assignment.", alert_type="warning")

FIXED_BIND = {f"f_{d}": fixed_selectors[d] for d in SWEEP_DIMS}

# ── Plot functions ────────────────────────────────────────────────────────────
def make_scalar(seq_dim, brow_dim, bcol_dim, **fkw):
    """Full curve along seq_dim for each batch cell (no frame slider needed)."""
    if _has_conflict(seq_dim, brow_dim, bcol_dim):
        return _WARN
    brow, bcol, fixed = _extract_roles(seq_dim, brow_dim, bcol_dim, fkw)
    combos, n_cols = _batch_combos(brow, bcol)
    plots = {}
    for rv, cv in combos:
        sel = dict(fixed)
        if rv is not None: sel[brow] = rv
        if cv is not None: sel[bcol] = cv
        da = ds["signal"].sel(sel)
        plots[_cell_key(brow, rv, bcol, cv)] = (
            hv.Curve((da.coords[seq_dim].values, da.values), kdims=[seq_dim], vdims=["signal"])
            .opts(title=_cell_key(brow, rv, bcol, cv), width=300, height=230, tools=["hover"])
        )
    if len(plots) == 1:
        return list(plots.values())[0]
    return hv.NdLayout(plots).cols(n_cols)


def make_gray(seq_dim, brow_dim, bcol_dim, seq_val, **fkw):
    if _has_conflict(seq_dim, brow_dim, bcol_dim):
        return _WARN
    brow, bcol, fixed = _extract_roles(seq_dim, brow_dim, bcol_dim, fkw)
    combos, n_cols = _batch_combos(brow, bcol)
    plots = {}
    for rv, cv in combos:
        sel = {**fixed, seq_dim: seq_val}
        if rv is not None: sel[brow] = rv
        if cv is not None: sel[bcol] = cv
        arr = ds["intensity_map"].sel(sel).values
        plots[_cell_key(brow, rv, bcol, cv)] = (
            hv.Image(arr, bounds=BOUNDS, kdims=["x", "y"], vdims=["intensity"])
            .opts(title=_cell_key(brow, rv, bcol, cv), cmap="viridis",
                  width=300, height=300, colorbar=True)
        )
    if len(plots) == 1:
        return list(plots.values())[0]
    return hv.NdLayout(plots).cols(n_cols)


def make_rgb(seq_dim, brow_dim, bcol_dim, seq_val, **fkw):
    if _has_conflict(seq_dim, brow_dim, bcol_dim):
        return _WARN
    brow, bcol, fixed = _extract_roles(seq_dim, brow_dim, bcol_dim, fkw)
    combos, n_cols = _batch_combos(brow, bcol)
    plots = {}
    for rv, cv in combos:
        sel = {**fixed, seq_dim: seq_val}
        if rv is not None: sel[brow] = rv
        if cv is not None: sel[bcol] = cv
        arr = ds["rgb_map"].sel(sel).values.astype(np.float32) / 255.0  # (H,W,3)
        plots[_cell_key(brow, rv, bcol, cv)] = (
            hv.RGB(arr, bounds=BOUNDS)
            .opts(title=_cell_key(brow, rv, bcol, cv), width=300, height=300)
        )
    if len(plots) == 1:
        return list(plots.values())[0]
    return hv.NdLayout(plots).cols(n_cols)


def make_pc(seq_dim, brow_dim, bcol_dim, seq_val, **fkw):
    if _has_conflict(seq_dim, brow_dim, bcol_dim):
        return _WARN
    brow, bcol, fixed = _extract_roles(seq_dim, brow_dim, bcol_dim, fkw)
    combos, n_cols = _batch_combos(brow, bcol)
    panes = []
    for rv, cv in combos:
        sel = {**fixed, seq_dim: seq_val}
        if rv is not None: sel[brow] = rv
        if cv is not None: sel[bcol] = cv
        pts = ds["pointcloud"].sel(sel).values  # (N_PTS, 3)
        title = _cell_key(brow, rv, bcol, cv) or "pointcloud"
        fig = go.Figure(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="markers",
            marker=dict(size=3, color=pts[:, 2], colorscale="Viridis", showscale=False),
        ))
        fig.update_layout(
            title=title, margin=dict(l=0, r=0, t=40, b=0),
            height=380, scene=dict(aspectmode="cube"),
        )
        panes.append(pn.pane.Plotly(fig, height=400))
    if len(panes) == 1:
        return panes[0]
    return pn.GridBox(*panes, ncols=n_cols, sizing_mode="stretch_width")


# ── Dynamic fixed-dim controls (hide dims assigned to roles) ─────────────────
def make_fixed_controls(seq_dim, brow_dim, bcol_dim):
    active = {seq_dim} | ({brow_dim} if brow_dim != "none" else set()) | ({bcol_dim} if bcol_dim != "none" else set())
    widgets = [fixed_selectors[d] for d in SWEEP_DIMS if d not in active]
    return pn.Column(*widgets) if widgets else pn.pane.Markdown("*All dims in active roles.*")


# ── Reactive bindings ─────────────────────────────────────────────────────────
_base = dict(seq_dim=sequence_dim_w, brow_dim=batch_row_w, bcol_dim=batch_col_w, **FIXED_BIND)
_framed = {**_base, "seq_val": sequence_slider}

scalar_view  = pn.bind(make_scalar, **_base)
gray_view    = pn.bind(make_gray,   **_framed)
rgb_view     = pn.bind(make_rgb,    **_framed)
pc_view      = pn.bind(make_pc,     **_framed)
fixed_ctrl   = pn.bind(make_fixed_controls, sequence_dim_w, batch_row_w, batch_col_w)

# ── Layout ────────────────────────────────────────────────────────────────────
tabs = pn.Tabs(
    ("📈 Scalar",     scalar_view),
    ("🖼️ Grayscale",  gray_view),
    ("🎨 RGB",        rgb_view),
    ("☁️ Pointcloud", pc_view),
    dynamic=True,
)

pn.template.FastListTemplate(
    title="Hypercube Explorer",
    sidebar=[
        pn.pane.Markdown("## Axis roles"),
        sequence_dim_w,
        sequence_slider,
        pn.layout.Divider(),
        pn.pane.Markdown("### Batch grid"),
        batch_row_w,
        batch_col_w,
        pn.layout.Divider(),
        pn.pane.Markdown("### Fixed dims"),
        fixed_ctrl,
    ],
    main=[tabs],
    sidebar_width=240,
).servable()
