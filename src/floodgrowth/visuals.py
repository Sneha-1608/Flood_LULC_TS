"""
src/floodgrowth/visuals.py   (LULC5)
====================================
Everything a reader sees: IEEE paper figures, the graphical abstract, the A0 poster and the
self-contained interactive dashboard (one HTML file). All numbers are passed in from saved results.

Colour roles (fixed everywhere, colour-blind checked):
  scenario  : Current 2025 = #257de0 (blue) | BAU 2035 = #f47230 (orange) | Flood-sensitive 2035 = #00b894 (aqua)
  hazard    : sequential light -> dark red (HAND classes)
  flood obs : #1f4e9c (dark blue) outline / fill
  new built : sequential purples by year of construction
  LULC      : ESA WorldCover convention (as in LULC2)
"""
import base64
import json
from pathlib import Path

import numpy as np

SCEN_COLORS = {"2017": "#9e9e9e", "2026": "#257de0", "2025": "#257de0", "2035_BAU": "#f47230", "2035_FS": "#00b894",
               "2035_FSG": "#f2a600", "2030_BAU": "#f9a67a", "2030_FS": "#7fdcc9"}
SCEN_LABELS = {"2017": "2017 (observed)", "2026": "2026 (observed, latest)", "2025": "Current (2025)", "2030_BAU": "2030 business-as-usual", "2035_BAU": "2035 business-as-usual",
               "2030_FS": "2030 flood-sensitive", "2035_FS": "2035 flood-sensitive planning",
               "2035_FSG": "2035 flood-sensitive + green infrastructure"}
HAZARD_COLORS = ["#f7f7f7", "#fdd49e", "#fc8d59", "#b30000"]
HAZARD_NAMES = ["Low (HAND >10 m)", "Moderate (5-10 m)", "High (2-5 m)", "Very high (<2 m)"]
LULC_COLORS = ["#419BDF", "#397D49", "#DFC35A", "#88B053", "#E49635", "#C4281B", "#A59B8F"]
LULC_NAMES = ["Water", "Trees", "Shrubland", "Grassland", "Cropland", "Built-up", "Bare/Sparse"]
FLOOD_BLUE = "#1f4e9c"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
COL1, COL2 = 3.5, 7.16           # IEEE column widths (inch)


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": "#999999",
                         "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})


def _save(fig, out_base):
    Path(out_base).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.png", dpi=300)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return f"{out_base}.png"


def _extent(grid):
    l, b, r, t = grid.bounds
    return [l / 1e3, r / 1e3, b / 1e3, t / 1e3]


def _map_ax(ax, grid, title=None, zoom=None):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#bbbbbb"); s.set_linewidth(0.5)
    if zoom is not None:
        ax.set_xlim(zoom[0], zoom[1]); ax.set_ylim(zoom[2], zoom[3])
    if title:
        ax.set_title(title, loc="left", fontweight="bold")


def _scalebar(ax, km=10):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    x = x1 - 0.05 * (x1 - x0) - km; y = y0 + 0.05 * (y1 - y0)
    ax.plot([x, x + km], [y, y], color=INK, lw=2, solid_capstyle="butt")
    ax.text(x + km / 2, y + 0.02 * (y1 - y0), f"{km} km", ha="center", va="bottom", fontsize=6.5)


def _masked(a, grid, bad=None):
    a = np.ma.masked_invalid(np.asarray(a, np.float32))
    if bad is not None:
        a = np.ma.masked_where(np.asarray(a) == bad, a)
    if grid.mask is not None:
        a = np.ma.masked_where(~grid.mask, a)
    return a


def _cat_cmap(colors):
    from matplotlib.colors import ListedColormap, BoundaryNorm
    return ListedColormap(colors), BoundaryNorm(np.arange(-0.5, len(colors) + 0.5, 1), len(colors))


def _legend_patches(ax, colors, names, loc="lower right", ncol=1, title=None):
    import matplotlib.patches as mp
    h = [mp.Patch(facecolor=c, edgecolor="#888888", lw=0.3, label=n) for c, n in zip(colors, names)]
    ax.legend(handles=h, loc=loc, ncol=ncol, frameon=True, framealpha=0.9, edgecolor="none", title=title,
              title_fontsize=7, handlelength=1.2)


# ---------------------------------------------------------------------------------------------
# Graphical abstract (no data needed)
# ---------------------------------------------------------------------------------------------
def graphical_abstract(out_base, numbers=None, region="Pune, India"):
    """Left-to-right workflow: satellite -> land cover -> future construction -> runoff -> flood risk -> planning."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon
    _style()
    n = numbers or {}
    fig, ax = plt.subplots(figsize=(COL2, 2.75))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40.5); ax.axis("off")
    steps = [
        ("Sentinel-2", n.get("s2", "2025, 48 scenes\n9 bands + indices"), "#257de0"),
        ("Land cover", n.get("lulc", "U-Net ResNet-50\n7 classes, 10 m"), "#6a4ce2"),
        ("Future\nconstruction", n.get("growth", "growth model\n2017-2023 to 2035"), "#f47230"),
        ("Runoff", n.get("runoff", "SCS-CN, IMD\n2-100 yr storms"), "#00b894"),
        ("Flood risk", n.get("risk", "HAND + exposure\nJuly 2024 check"), "#b30000"),
        ("Planning", n.get("plan", "priority catchments\nflood-safe zoning"), "#008a17"),
    ]
    w, gap, y0, h = 14.2, 2.3, 11.5, 20.5
    for i, (title, sub, col) in enumerate(steps):
        x = 1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.25,rounding_size=1.6", fc="white",
                                    ec=col, lw=1.6))
        ax.add_patch(Rectangle((x, y0 + h - 1.2), w, 1.2, fc=col, ec="none"))
        cx, cy = x + w / 2, y0 + h - 6.0
        _icon(ax, i, cx, cy, col)
        ax.text(cx, y0 + 8.4, title, ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK,
                linespacing=1.0)
        ax.text(cx, y0 + 3.0, sub, ha="center", va="center", fontsize=5.5, color=INK2, linespacing=1.15)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.2, y0 + h / 2), (x + w + gap - 0.2, y0 + h / 2),
                                         arrowstyle="-|>", mutation_scale=8, color="#888888", lw=1))
    ax.text(50, 37.5, f"From satellite land-cover maps to flood-risk-aware urban planning ({region})",
            ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(50, 34.2, "Open global data  -  any region, one config file  -  single T4 GPU  -  validated against an observed flood",
            ha="center", va="center", fontsize=6.8, color=INK2)
    msg = n.get("headline", "Where a city grows next decides how much more rain runs off - and who is in the water's way.")
    ax.add_patch(FancyBboxPatch((6, 1.6), 88, 6.4, boxstyle="round,pad=0.2,rounding_size=1.2", fc="#f3f6fb",
                                ec="none"))
    ax.text(50, 4.8, msg, ha="center", va="center", fontsize=7.2, color=INK, style="italic")
    return _save(fig, out_base)


def _icon(ax, i, cx, cy, col):
    from matplotlib.patches import Rectangle, Circle, Polygon, FancyArrowPatch
    if i == 0:      # satellite
        ax.add_patch(Rectangle((cx - 1.2, cy - 1.2), 2.4, 2.4, fc=col, ec="none"))
        ax.add_patch(Rectangle((cx - 4.6, cy - 0.7), 3.0, 1.4, fc="#9cc3f0", ec=col, lw=0.6))
        ax.add_patch(Rectangle((cx + 1.6, cy - 0.7), 3.0, 1.4, fc="#9cc3f0", ec=col, lw=0.6))
        for k in range(3):
            ax.plot([cx - 1 + k, cx - 2.6 + 2.4 * k], [cy - 1.6, cy - 3.6], color=col, lw=0.5, alpha=0.6)
    elif i == 1:    # land cover mosaic
        cs = LULC_COLORS
        pat = [[4, 4, 3, 1], [4, 5, 5, 1], [0, 5, 3, 2], [0, 4, 4, 2]]
        for r in range(4):
            for c in range(4):
                ax.add_patch(Rectangle((cx - 3 + 1.5 * c, cy + 1.5 - 1.5 * r), 1.45, 1.45, fc=cs[pat[r][c]], ec="white",
                                       lw=0.3))
    elif i == 2:    # buildings growing
        for k, (hh, a) in enumerate([(2.2, 1), (3.6, 1), (5.0, 0.45)]):
            ax.add_patch(Rectangle((cx - 3.4 + 2.4 * k, cy - 2.6), 1.9, hh, fc=col, alpha=a, ec="none"))
        ax.add_patch(FancyArrowPatch((cx - 3.5, cy + 2.6), (cx + 3.6, cy + 3.2), arrowstyle="-|>", mutation_scale=6,
                                     color=INK2, lw=0.7))
    elif i == 3:    # rain + runoff
        for k in range(5):
            ax.plot([cx - 3 + 1.4 * k, cx - 3.5 + 1.4 * k], [cy + 3, cy + 1.6], color=col, lw=0.9)
        xs = np.linspace(cx - 4, cx + 4, 30)
        ax.plot(xs, cy - 1.2 + 0.5 * np.sin(xs * 2), color=col, lw=1.4)
        ax.plot(xs, cy - 2.4 + 0.5 * np.sin(xs * 2 + 1), color=col, lw=1.0, alpha=0.6)
    elif i == 4:    # flood risk: houses + water
        for k in range(2):
            x = cx - 3 + 3.4 * k
            ax.add_patch(Rectangle((x, cy - 1.4), 2.2, 2.0, fc="#dddddd", ec=INK2, lw=0.4))
            ax.add_patch(Polygon([[x - 0.3, cy + 0.6], [x + 1.1, cy + 2.0], [x + 2.5, cy + 0.6]], fc=col, ec="none"))
        ax.add_patch(Rectangle((cx - 4.5, cy - 3.2), 9, 1.6, fc=FLOOD_BLUE, alpha=0.75, ec="none"))
    else:           # planning: map pin + check
        ax.add_patch(Circle((cx, cy + 0.8), 2.0, fc=col, ec="none"))
        ax.add_patch(Polygon([[cx - 1.6, cy - 0.4], [cx + 1.6, cy - 0.4], [cx, cy - 3.2]], fc=col, ec="none"))
        ax.plot([cx - 0.9, cx - 0.2, cx + 1.0], [cy + 0.8, cy + 0.1, cy + 1.6], color="white", lw=1.3)


# ---------------------------------------------------------------------------------------------
# Paper figures
# ---------------------------------------------------------------------------------------------
def fig_growth(grid, built_hist, year_built_bau, demand_obs, demand_fn, proj_years, out_base, zoom=None,
               hindcast=None, region_name="the study area"):
    """(a) map of built-up 2017/2023 + projected construction by year  (b) built area trend + projection."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    _style()
    fig = plt.figure(figsize=(COL2, 3.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1], wspace=0.28)
    ax = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1])
    y0, y1 = min(built_hist), max(built_hist)
    base = np.zeros(built_hist[y1].shape, np.float32)
    base[built_hist[y1]] = 2; base[built_hist[y0]] = 3
    ax.imshow(_masked(np.where(grid.mask, 1, np.nan), grid), extent=_extent(grid), cmap=ListedColormap(["#f2f2f2"]),
              interpolation="nearest")
    ax.imshow(np.ma.masked_where(base == 0, base), extent=_extent(grid), cmap=ListedColormap(["#9e9e9e", "#4d4d4d"]),
              vmin=2, vmax=3, interpolation="nearest")
    yb = np.where(year_built_bau > 0, year_built_bau, np.nan).astype(np.float32)
    im = ax.imshow(_masked(yb, grid), extent=_extent(grid), cmap="Purples", vmin=min(proj_years) - 4,
                   vmax=max(proj_years), interpolation="nearest")
    _map_ax(ax, grid, "(a) Built-up land and projected new construction (BAU)", zoom)
    _scalebar(ax, 10)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03)
    cb.set_label("year of projected construction", fontsize=7); cb.outline.set_visible(False)
    _legend_patches(ax, ["#4d4d4d", "#9e9e9e"], [f"built by {y0}", f"built {y0 + 1}-{y1}"], loc="upper left")
    ys = sorted(demand_obs)
    px = grid.pixel_area_km2()
    ax2.plot(ys, [demand_obs[y] * px for y in ys], "o-", color=SCEN_COLORS["2025"], lw=2, ms=4,
             label="observed (IO 10 m, persistent)")
    yp = list(range(ys[-1], max(proj_years) + 1))
    ax2.plot(yp, [demand_fn(y) * px for y in yp], "--", color=SCEN_COLORS["2035_BAU"], lw=2,
             label="projected demand (linear trend)")
    for y in proj_years:
        v = demand_fn(y) * px
        ax2.plot([y], [v], "o", color=SCEN_COLORS["2035_BAU"], ms=5)
        ax2.annotate(f"{v:,.0f} km²", (y, v), xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=6.8)
    ax2.set_ylabel(f"built-up area in {region_name} (km²)"); ax2.set_title("(b) Built-up growth", loc="left",
                                                                           fontweight="bold")
    ax2.legend(loc="upper left", frameon=False)
    if hindcast:
        m, r = hindcast["model"]["fom"], hindcast["null_random"]["fom"]
        ax2.text(0.98, 0.04, f"hindcast {hindcast['validation']}: FoM {m:.2f}\n(random allocation {r:.2f}),"
                 f" AUC {hindcast['potential_model']['auc_holdout']:.2f}", transform=ax2.transAxes, ha="right",
                 va="bottom", fontsize=6.5, color=INK2)
    return _save(fig, out_base)


def fig_hindcast(grid, built_t1, built_t2_obs, built_t2_sim, out_base, zoom, hc):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    _style()
    obs = built_t2_obs & ~built_t1
    sim = built_t2_sim & ~built_t1
    cat = np.zeros(obs.shape, np.uint8)
    cat[built_t1] = 1; cat[obs & sim] = 2; cat[obs & ~sim] = 3; cat[~obs & sim] = 4
    cols = ["#f2f2f2", "#9e9e9e", "#008a17", "#ec4647", "#257de0"]
    fig, ax = plt.subplots(figsize=(COL1, 3.0))
    ax.imshow(_masked(cat, grid), extent=_extent(grid), cmap=ListedColormap(cols), vmin=-0.5, vmax=4.5,
              interpolation="nearest")
    _map_ax(ax, grid, f"Hindcast {hc['validation']}  (FoM {hc['model']['fom']:.2f})", zoom)
    _scalebar(ax, 5)
    _legend_patches(ax, cols[1:], ["already built", "hit (observed & predicted)", "miss (observed only)",
                                   "false alarm (predicted only)"], loc="lower right")
    return _save(fig, out_base)


def fig_hazard_exposure(grid, hazard, built_now, flooded, out_base, zoom=None, sites=None, val=None,
                        city_label="City", event_label="observed flood (Sentinel-1)"):
    """(a) district HAND hazard + built-up  (b) zoom on the city with the observed Sentinel-1 flood."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 3.2), gridspec_kw={"wspace": 0.06})
    cm, nm = _cat_cmap(HAZARD_COLORS)
    for k, ax in enumerate(axes):
        ax.imshow(_masked(hazard, grid), extent=_extent(grid), cmap=cm, norm=nm, interpolation="nearest")
        ax.imshow(np.ma.masked_where(~(built_now & grid.mask), built_now), extent=_extent(grid),
                  cmap=ListedColormap(["#333333"]), alpha=0.55, interpolation="nearest")
        if k == 1 and flooded is not None:
            ax.imshow(np.ma.masked_where(~flooded, flooded), extent=_extent(grid), cmap=ListedColormap([FLOOD_BLUE]),
                      interpolation="nearest")
        if k == 1 and sites is not None and len(sites):
            ax.plot(sites["x_km"], sites["y_km"], "o", mfc="none", mec="black", ms=6, mew=1.0)
            for _, s in sites.iterrows():
                ax.annotate(s["name"], (s["x_km"], s["y_km"]), xytext=(4, 3), textcoords="offset points", fontsize=5.8)
    _map_ax(axes[0], grid, "(a) HAND flood hazard and built-up land")
    _scalebar(axes[0], 20)
    _map_ax(axes[1], grid, f"(b) {city_label}: {event_label}", zoom)
    _scalebar(axes[1], 5)
    import matplotlib.patches as mp
    h = [mp.Patch(fc=c, ec="#888", lw=0.3, label=n) for c, n in zip(HAZARD_COLORS, HAZARD_NAMES)]
    h += [mp.Patch(fc="#333333", alpha=0.55, label="built-up (latest year)"), mp.Patch(fc=FLOOD_BLUE, label="Sentinel-1 flood")]
    fig.legend(handles=h, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.08), fontsize=6.3,
               handlelength=1.0, columnspacing=1.0)
    if val:
        axes[1].text(0.02, 0.98, f"{100 * val['hit_rate_floodprone']:.0f}% of detected flood on high/very-high\n"
                     f"hazard land, which is {100 * (val['share_of_area_in_high'] + val['share_of_area_in_very_high']):.0f}% "
                     f"of the area (x{val['enrichment_floodprone']:.1f})", transform=axes[1].transAxes, fontsize=6.3, va="top",
                     bbox=dict(fc="white", ec="none", alpha=0.85))
    return _save(fig, out_base)


def fig_scenarios(grid, year_built_bau, year_built_fs, hazard, out_base, zoom, stats):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 3.1), gridspec_kw={"wspace": 0.05})
    cm, nm = _cat_cmap(["#fbfbfb", "#fbfbfb", "#fdd0b8", "#f4a582"])
    for ax, yb, key in [(axes[0], year_built_bau, "2035_BAU"), (axes[1], year_built_fs, "2035_FS")]:
        ax.imshow(_masked(hazard, grid), extent=_extent(grid), cmap=cm, norm=nm, interpolation="nearest")
        ax.imshow(np.ma.masked_where(yb == 0, yb), extent=_extent(grid), cmap=ListedColormap([SCEN_COLORS[key]]),
                  interpolation="nearest")
        s = stats[key]
        _map_ax(ax, grid, f"{'(a)' if key.endswith('BAU') else '(b)'} {SCEN_LABELS[key]}", zoom)
        ax.text(0.02, 0.98, f"new construction on flood-prone land: {s['new_on_floodprone_km2']:.1f} km² "
                f"({s['new_on_floodprone_pct']:.0f}%)", transform=ax.transAxes, fontsize=6.5, va="top",
                bbox=dict(fc="white", ec="none", alpha=0.85))
        _scalebar(ax, 5)
    import matplotlib.patches as mp
    h = [mp.Patch(fc=SCEN_COLORS["2035_BAU"], label="new construction to 2035, BAU"),
         mp.Patch(fc=SCEN_COLORS["2035_FS"], label="new construction to 2035, flood-sensitive"),
         mp.Patch(fc="#f4a582", label="flood-prone land (HAND < 5 m)")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.08))
    return _save(fig, out_base)


def fig_runoff(summary_df, out_base, T_list=(2, 10, 25, 50, 100), order=("2017", "2025", "2026", "2035_BAU", "2035_FS", "2035_FSG"),
               base="2026"):
    """District-total runoff volume per design storm for each scenario (grouped bars, one axis)."""
    import matplotlib.pyplot as plt
    _style()
    scen = [s for s in order if s in set(summary_df["scenario"])]
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    x = np.arange(len(T_list)); w = 0.84 / len(scen)
    tot = summary_df.groupby("scenario")[[f"V{T}_Mm3" for T in T_list]].sum()
    for i, s in enumerate(scen):
        v = tot.loc[s].to_numpy()
        ax.bar(x + (i - (len(scen) - 1) / 2) * w, v, w * 0.92, color=SCEN_COLORS[s], label=SCEN_LABELS[s])
    base = tot.loc[base if base in tot.index else scen[0]].to_numpy()
    if "2035_BAU" in tot.index:
        inc = 100 * (tot.loc["2035_BAU"].to_numpy() / base - 1)
        for j, T in enumerate(T_list):
            ax.annotate(f"{inc[j]:+.1f}%", (x[j] + (scen.index("2035_BAU") - (len(scen) - 1) / 2) * w,
                                            tot.loc["2035_BAU"].iloc[j]),
                        xytext=(0, 2), textcoords="offset points", ha="center", fontsize=5.8, color=INK2)
    ax.set_xticks(x, [f"{T}-yr" for T in T_list]); ax.set_ylabel("1-day storm runoff volume (million m³)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.3)
    ax.margins(y=0.08)
    ax.grid(axis="x", visible=False)
    return _save(fig, out_base)


def fig_priority(grid, prio_raster, catch_gdf, top_df, out_base, n_label=8):
    import matplotlib.pyplot as plt
    _style()
    cols = ["#fde0c5", "#facba6", "#f8b58b", "#b30000"]
    cm, nm = _cat_cmap(cols)
    fig, ax = plt.subplots(figsize=(COL1, 3.1))
    ax.imshow(_masked(np.where(prio_raster >= 0, prio_raster, np.nan), grid), extent=_extent(grid), cmap=cm, norm=nm,
              interpolation="nearest")
    for g in catch_gdf.geometry:
        for p in getattr(g, "geoms", [g]):
            xs, ys = p.exterior.xy
            ax.plot(np.asarray(xs) / 1e3, np.asarray(ys) / 1e3, color="white", lw=0.25)
    top = catch_gdf.set_index("catch_id").loc[top_df.index[:n_label]]
    for rank, (cid, g) in enumerate(top.geometry.items(), 1):
        c = g.representative_point()
        ax.text(c.x / 1e3, c.y / 1e3, str(rank), ha="center", va="center", fontsize=6.5, fontweight="bold",
                color="white", bbox=dict(boxstyle="circle,pad=0.15", fc=INK, ec="none"))
    _map_ax(ax, grid, "Catchment priority for flood-sensitive planning")
    _scalebar(ax, 20)
    _legend_patches(ax, cols, ["Low", "Medium", "High", "Very high"], loc="lower left", title="priority")
    return _save(fig, out_base)


def fig_validation_bars(val, out_base):
    import matplotlib.pyplot as plt
    _style()
    names = ["low", "moderate", "high", "very_high"]
    fig, ax = plt.subplots(figsize=(COL1, 2.0))
    x = np.arange(4)
    ax.bar(x - 0.2, [100 * val[f"share_of_area_in_{n}"] for n in names], 0.38, color="#bdbdbd", label="share of land area")
    ax.bar(x + 0.2, [100 * val[f"share_of_flood_in_{n}"] for n in names], 0.38, color=FLOOD_BLUE,
           label="share of observed flood (S1, 2024)")
    ax.set_xticks(x, ["Low", "Moderate", "High", "Very high"]); ax.set_xlabel("HAND hazard class")
    ax.set_ylabel("%"); ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.grid(axis="x", visible=False)
    return _save(fig, out_base)


# ---------------------------------------------------------------------------------------------
# Latest-years figures (2017 -> 2026 observed, 2027 -> 2035 projected)
# ---------------------------------------------------------------------------------------------
def fig_builtup_timeseries(io_km2, unet_km2, overlap_year, proj_lin, proj_hi, out_base, region_name="the study area"):
    """Built-up area: published product, our U-Net years (spliced), and projection with demand range."""
    import matplotlib.pyplot as plt
    _style()
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    yi = sorted(io_km2)
    ax.plot(yi, [io_km2[y] for y in yi], "o-", color="#257de0", lw=2, ms=3.5, label="published annual maps (IO/Esri)")
    yu = sorted(unet_km2)
    if yu:
        ax.plot(yu, [unet_km2[y] for y in yu], "s-", color="#6a4ce2", lw=2, ms=4, label="our U-Net (cross-calibrated)")
    yp = sorted(proj_lin)
    ax.plot(yp, [proj_lin[y] for y in yp], "--", color=SCEN_COLORS["2035_BAU"], lw=2, label="projected demand (linear)")
    if proj_hi:
        ax.fill_between(yp, [proj_lin[y] for y in yp], [proj_hi[y] for y in yp], color=SCEN_COLORS["2035_BAU"],
                        alpha=0.18, lw=0, label="range to exponential trend")
    from matplotlib.ticker import MaxNLocator
    ax.axvline(overlap_year, color=INK2, lw=0.8, ls=":")
    ax.text(overlap_year + 0.15, ax.get_ylim()[0], "calibration\noverlap", fontsize=5.8, color=INK2, va="bottom")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel(f"built-up area, {region_name} (km²)")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    return _save(fig, out_base)


def fig_construction_history(grid, year_first_built, year_built_proj, flood_union, out_base, zoom=None,
                             periods=((2018, 2021), (2022, 2024), (2025, 2026))):
    """Where construction happened (observed, by period) and where it is projected, against observed floods."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    _style()
    cols = ["#d9d0f5", "#a08ce8", "#4b2fb8"]
    fig, ax = plt.subplots(figsize=(COL1, 3.1))
    ax.imshow(_masked(np.where(grid.mask, 1, np.nan), grid), extent=_extent(grid), cmap=ListedColormap(["#f4f4f4"]),
              interpolation="nearest")
    cat = np.zeros(year_first_built.shape, np.float32)
    for k, (a, b) in enumerate(periods, 1):
        cat[(year_first_built >= a) & (year_first_built <= b)] = k
    ax.imshow(np.ma.masked_where(cat == 0, cat), extent=_extent(grid), cmap=ListedColormap(cols), vmin=0.5,
              vmax=len(periods) + 0.5, interpolation="nearest")
    ax.imshow(np.ma.masked_where(year_built_proj == 0, year_built_proj > 0), extent=_extent(grid),
              cmap=ListedColormap([SCEN_COLORS["2035_BAU"]]), interpolation="nearest")
    if flood_union is not None:
        ax.contour(flood_union.astype(np.uint8), levels=[0.5], colors=[FLOOD_BLUE], linewidths=0.5,
                   extent=_extent(grid), origin="upper")
    _map_ax(ax, grid, "Construction: observed and projected", zoom)
    _scalebar(ax, 5 if zoom else 20)
    names = [f"built {a}-{b}" + (" (our U-Net)" if a >= 2025 else "") for a, b in periods] + ["projected to 2035 (BAU)",
                                                                                              "observed floods 2024-26"]
    _legend_patches(ax, cols + [SCEN_COLORS["2035_BAU"], FLOOD_BLUE], names, loc="lower left")
    ax.get_legend().set_title(None)
    for t in ax.get_legend().get_texts():
        t.set_fontsize(5.8)
    return _save(fig, out_base)


def fig_flood_events(grid, events, recurrence_map, built_now, out_base, zoom):
    """Small multiples: each observed event + recurrence (how often each pixel flooded)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    _style()
    n = len(events) + 1
    fig, axes = plt.subplots(1, n, figsize=(COL2, 2.25), gridspec_kw={"wspace": 0.04})
    axes = np.atleast_1d(axes)
    for ax, (name, fl) in zip(axes[:-1], events):
        ax.imshow(np.ma.masked_where(~(built_now & grid.mask), built_now), extent=_extent(grid),
                  cmap=ListedColormap(["#bdbdbd"]), interpolation="nearest")
        ax.imshow(np.ma.masked_where(~fl, fl), extent=_extent(grid), cmap=ListedColormap([FLOOD_BLUE]),
                  interpolation="nearest")
        _map_ax(ax, grid, None, zoom)
        ax.set_title(name, fontsize=7)
    rc = recurrence_map.astype(np.float32)
    im = axes[-1].imshow(np.ma.masked_where(rc == 0, rc), extent=_extent(grid), cmap="Blues", vmin=0.5,
                         vmax=max(len(events), 1) + 0.2, interpolation="nearest")
    _map_ax(axes[-1], grid, None, zoom)
    axes[-1].set_title("flood recurrence (events)", fontsize=7)
    _scalebar(axes[-1], 5)
    cb = fig.colorbar(im, ax=axes[-1], fraction=0.05, pad=0.02, ticks=range(1, len(events) + 1))
    cb.outline.set_visible(False)
    return _save(fig, out_base)


def fig_exposure_trend(hist, proj, out_base, label="built-up inside observed flood extent (km²)"):
    """hist {year: km2} observed 2017-2026; proj {scenario: {year: km2}}. One axis."""
    import matplotlib.pyplot as plt
    _style()
    fig, ax = plt.subplots(figsize=(COL1, 2.3))
    yh = sorted(hist)
    ax.plot(yh, [hist[y] for y in yh], "o-", color="#257de0", lw=2, ms=3.5, label="observed")
    for k, d in proj.items():
        yy = sorted(d)
        ax.plot([yh[-1]] + yy, [hist[yh[-1]]] + [d[y] for y in yy], "--o", color=SCEN_COLORS.get(k, "#888"), lw=1.8,
                ms=3, label=SCEN_LABELS.get(k, k))
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel(label, fontsize=7)
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    return _save(fig, out_base)


def fig_rain_trend(amax_df, trend, out_base, source=""):
    import matplotlib.pyplot as plt
    _style()
    d = amax_df.groupby("year")["max_1day_mm"].mean()
    fig, ax = plt.subplots(figsize=(COL1, 2.0))
    ax.bar(d.index, d.values, color="#9cc3f0", width=0.8, label="annual max 1-day rain (area mean)")
    if np.isfinite(trend.get("sen_slope_mm_per_decade", np.nan)):
        y0 = d.index.min()
        med = np.median(d.values - trend["sen_slope_mm_per_decade"] / 10 * (d.index - y0))
        ax.plot(d.index, med + trend["sen_slope_mm_per_decade"] / 10 * (d.index - y0), color="#b30000", lw=1.6,
                label=f"Sen slope {trend['sen_slope_mm_per_decade']:+.1f} mm/decade (p={trend['p_value']:.2f})")
    ax.set_ylabel("mm"); ax.legend(frameon=False, fontsize=6, loc="upper left"); ax.grid(axis="x", visible=False)
    if source:
        ax.text(1, -0.22, source, transform=ax.transAxes, ha="right", fontsize=5.5, color=INK2)
    return _save(fig, out_base)


# ---------------------------------------------------------------------------------------------
# Poster (A0 portrait) - assembled from the saved figure PNGs + numbers
# ---------------------------------------------------------------------------------------------
def poster_a0(out_pdf, fig_paths, numbers, title, authors, affiliation, refs, qr_png=None):
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    from matplotlib.patches import FancyBboxPatch, Rectangle
    W, H = 33.11, 46.81
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.add_patch(Rectangle((0, H - 5.4), W, 5.4, fc="#0d2b52", ec="none"))
    ax.text(1.2, H - 1.9, title, fontsize=58, color="white", fontweight="bold", va="center")
    ax.text(1.2, H - 3.6, authors, fontsize=30, color="#dfe8f5", va="center")
    ax.text(1.2, H - 4.6, affiliation, fontsize=24, color="#b9c9e2", va="center")
    ax.text(W - 1.2, H - 4.6, "IEEE IGARSS 2027 - Reykjavik", fontsize=24, color="#b9c9e2", va="center", ha="right")
    # key-number banner
    kn = numbers.get("key_numbers", [])
    bw = (W - 2.4 - 0.6 * (len(kn) - 1)) / max(len(kn), 1)
    for i, (val, lab) in enumerate(kn):
        x = 1.2 + i * (bw + 0.6)
        ax.add_patch(FancyBboxPatch((x, H - 9.6), bw, 3.4, boxstyle="round,pad=0.1,rounding_size=0.3", fc="#f3f6fb",
                                    ec="none"))
        ax.text(x + bw / 2, H - 7.3, val, fontsize=54, fontweight="bold", color="#0d2b52", ha="center", va="center")
        ax.text(x + bw / 2, H - 8.9, lab, fontsize=19, color=INK2, ha="center", va="center", wrap=True)

    def panel(x, y, w, h, heading, img=None, text=None):
        ax.text(x, y + h + 0.35, heading, fontsize=30, fontweight="bold", color="#0d2b52", va="bottom")
        ax.plot([x, x + w], [y + h + 0.2, y + h + 0.2], color="#f47230", lw=4)
        if img and Path(img).exists():
            im = mpimg.imread(img)
            ih, iw = im.shape[:2]
            s = min(w / iw, (h - (2.2 if text else 0)) / ih)
            dw, dh = iw * s, ih * s
            sub = fig.add_axes([(x + (w - dw) / 2) / W, (y + h - dh) / H, dw / W, dh / H])
            sub.imshow(im); sub.axis("off")
        if text:
            ax.text(x, y + (0.2 if img else h - 0.4), text, fontsize=19, va="bottom" if img else "top", color=INK,
                    wrap=True, linespacing=1.35)

    cw = (W - 3.6) / 2
    xL, xR = 1.2, 1.2 + cw + 1.2
    hw = (cw - 0.8) / 2
    panel(xL, H - 17.2, W * 0.58, 6.0, "Why it matters", fig_paths.get("abstract"))
    panel(xL + W * 0.62, H - 17.2, W - 2.4 - W * 0.62, 6.0, numbers.get("h_ts", "Built-up 2017-2026 and beyond"),
          fig_paths.get("timeseries"))
    panel(xL, H - 28.2, cw, 9.4, numbers.get("h_growth", "1  Where the city builds: observed and projected"),
          fig_paths.get("history") or fig_paths.get("growth"), numbers.get("txt_growth"))
    panel(xR, H - 28.2, cw, 9.4, numbers.get("h_flood", "2  Observed floods 2024-2026 vs predicted hazard"),
          fig_paths.get("events") or fig_paths.get("hazard"), numbers.get("txt_hazard"))
    panel(xL, H - 39.2, hw, 9.4, "3  Planning scenarios", fig_paths.get("scenarios"), numbers.get("txt_scen"))
    panel(xL + hw + 0.8, H - 39.2, hw, 9.4, "4  Homes in harm's way", fig_paths.get("exposure"), numbers.get("txt_exposure"))
    panel(xR, H - 39.2, hw, 9.4, "5  Storm runoff", fig_paths.get("runoff"), numbers.get("txt_runoff"))
    panel(xR + hw + 0.8, H - 39.2, hw, 9.4, "6  Where to act first", fig_paths.get("priority"))
    ax.add_patch(FancyBboxPatch((1.2, 2.4), W - 2.4, 4.2, boxstyle="round,pad=0.1,rounding_size=0.3", fc="#0d2b52",
                                ec="none"))
    ax.text(2.0, 6.1, "Take-home for society", fontsize=30, fontweight="bold", color="white", va="top")
    ax.text(2.0, 4.9, numbers.get("takehome", ""), fontsize=21, color="white", va="top", wrap=True, linespacing=1.4)
    ax.text(1.2, 1.0, refs, fontsize=13, color=INK2, va="bottom", wrap=True)
    if qr_png and Path(qr_png).exists():
        sub = fig.add_axes([(W - 4.6) / W, 2.7 / H, 3.6 / W, 3.6 / H]); sub.imshow(mpimg.imread(qr_png)); sub.axis("off")
    Path(out_pdf).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(str(out_pdf).replace(".pdf", "_preview.png"), dpi=40)
    plt.close(fig)
    return out_pdf


# ---------------------------------------------------------------------------------------------
# Interactive dashboard: ONE self-contained HTML file (Leaflet + Chart.js from cdnjs)
# ---------------------------------------------------------------------------------------------
def _b64(png):
    return "data:image/png;base64," + base64.b64encode(Path(png).read_bytes()).decode()


def dashboard_html(out_html, layers, data, title="Land cover, future construction and flood risk"):
    """
    layers : list of {"id","name","png","bounds","group","legend":[(color,label),...],"default":bool}
    data   : dict with keys  kpis, trend{years,observed,projected_years,projected},
             runoff{T:[...], scen:{key:[...]}}, top_catchments[list of dict], validation{...}, notes[str]
    """
    L = [{**l, "src": _b64(l["png"])} for l in layers]
    for l in L:
        l.pop("png", None)
    payload = json.dumps({"layers": L, "data": data, "colors": SCEN_COLORS, "labels": SCEN_LABELS})
    html = DASHBOARD_TEMPLATE.replace("__TITLE__", title).replace("__PAYLOAD__", payload)
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    Path(out_html).write_text(html, encoding="utf-8")
    return out_html


DASHBOARD_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f5f6f8;--text-primary:#191919;--text-secondary:#666;
 --border:#e2e4e8;--accent:#0d2b52;--s1:#257de0;--s2:#f47230;--s3:#00b894}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222;--text-primary:#efefef;
 --text-secondary:#9c9c9c;--border:#333;--accent:#9cc3f0;--s1:#338ced;--s2:#e76624;--s3:#00a888}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;
 --surface-2:#222;--text-primary:#efefef;--text-secondary:#9c9c9c;--border:#333;--accent:#9cc3f0;--s1:#338ced;--s2:#e76624;--s3:#00a888}}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.viz-root{background:var(--surface-2);color:var(--text-primary);min-height:100vh}
header{padding:20px 28px 8px}h1{font-size:22px;margin:0 0 4px;color:var(--accent)}header p{margin:0;color:var(--text-secondary);font-size:14px;max-width:980px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;padding:12px 28px}
.kpi{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:28px;font-weight:700;color:var(--accent);font-variant-numeric:tabular-nums}.kpi .l{font-size:13px;color:var(--text-secondary);margin-top:4px}
.grid{display:grid;grid-template-columns:1.6fr 1fr;gap:14px;padding:6px 28px 28px}@media(max-width:1000px){.grid{grid-template-columns:1fr}}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.card h2{font-size:15px;margin:0 0 8px}.card .sub{font-size:12.5px;color:var(--text-secondary);margin:-4px 0 10px}
#map{height:560px;border-radius:8px}
.controls{display:flex;flex-wrap:wrap;gap:6px 14px;margin-bottom:8px;font-size:13px}
.controls label{display:flex;align-items:center;gap:5px;cursor:pointer}
.swipe{display:flex;align-items:center;gap:10px;font-size:13px;margin:8px 0;color:var(--text-secondary)}
.swipe input{flex:1}
.legend{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:12px;margin-top:8px;color:var(--text-secondary)}
.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px;vertical-align:-2px;border:1px solid rgba(0,0,0,.15)}
table{border-collapse:collapse;width:100%;font-size:12.5px}th,td{padding:6px 6px;border-bottom:1px solid var(--border);text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}th{color:var(--text-secondary);font-weight:600}
.badge{display:inline-block;padding:1px 7px;border-radius:9px;font-size:11px;font-weight:600}
.notes{font-size:12px;color:var(--text-secondary);padding:0 28px 26px;max-width:1100px}
.tabs{display:flex;gap:6px;margin-bottom:8px}.tabs button{border:1px solid var(--border);background:var(--surface-2);color:var(--text-primary);
 padding:4px 10px;border-radius:6px;cursor:pointer;font-size:12.5px}.tabs button.on{background:var(--accent);color:var(--surface-1)}
.leaflet-container{background:var(--surface-2)}
</style></head>
<body><div class="viz-root">
<header><h1>__TITLE__</h1>
<p>Satellite land-cover mapping (Sentinel-2, U-Net), a validated urban-growth model and terrain-based flood hazard, combined to show
where future construction would increase runoff and put people in harm's way &mdash; and how flood-sensitive planning changes that.</p></header>
<section class="kpis" id="kpis"></section>
<section class="grid">
 <div class="card"><h2>Map explorer</h2><div class="sub">Toggle layers. Drag the slider to compare the left and right layer.</div>
  <div class="controls" id="layerCtl"></div>
  <div class="swipe"><span id="leftName">left</span><input id="swipe" type="range" min="0" max="100" value="50" aria-label="swipe position"><span id="rightName">right</span></div>
  <div id="map" role="img" aria-label="Map of the study region with selectable layers"></div><div class="legend" id="legend"></div></div>
 <div style="display:grid;gap:14px">
  <div class="card"><h2>Built-up growth</h2><div class="sub">Observed 2017&ndash;2023 and projected demand (km&sup2;)</div><canvas id="trend" height="210"></canvas></div>
  <div class="card"><h2>Storm runoff by scenario</h2><div class="sub">District total, 1-day design storms (million m&sup3;)</div><canvas id="runoff" height="210"></canvas></div>
  <div class="card" id="expcard"><h2>Homes in harm's way</h2><div class="sub">Built-up area inside the observed flood extent (km&sup2;)</div><canvas id="exposure" height="200"></canvas></div>
 </div>
 <div class="card"><h2>Where to act first</h2><div class="sub">Catchments ranked by runoff increase and built-up exposure on flood-prone land (2035, BAU)</div>
  <div class="tabs"><button class="on" data-t="tbl">Table</button><button data-t="bar">Chart</button></div>
  <div id="tbl"></div><canvas id="topbar" height="260" style="display:none"></canvas></div>
 <div class="card"><h2>Validation against an observed flood</h2><div class="sub">Sentinel-1 flood extent vs predicted hazard classes</div>
  <canvas id="val" height="230"></canvas><div id="valtxt" class="sub" style="margin-top:8px"></div><div id="evtbl"></div></div>
</section>
<div class="notes" id="notes"></div>
</div>
<script>
const P=__PAYLOAD__;const D=P.data;
const css=n=>getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(n).trim();
document.getElementById('kpis').innerHTML=D.kpis.map(k=>`<div class="kpi"><div class="v">${k.value}</div><div class="l">${k.label}</div></div>`).join('');
// ---- map
const map=L.map('map',{zoomSnap:0.25,attributionControl:true});
L.tileLayer('https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png',{attribution:'&copy; OpenStreetMap, &copy; CARTO',maxZoom:15}).addTo(map);
const ov={};let all=null;
P.layers.forEach(l=>{ov[l.id]=L.imageOverlay(l.src,l.bounds,{opacity:1,interactive:false,className:'ov-'+l.id});const b=L.latLngBounds(l.bounds);all=all?all.extend(b):b;});
map.fitBounds(all);
const ctl=document.getElementById('layerCtl');const leftSel=document.createElement('select');const rightSel=document.createElement('select');
P.layers.forEach(l=>{const lab=document.createElement('label');lab.innerHTML=`<input type="checkbox" ${l.default?'checked':''} data-id="${l.id}"> ${l.name}`;ctl.appendChild(lab);
 leftSel.add(new Option(l.name,l.id));rightSel.add(new Option(l.name,l.id));if(l.default)ov[l.id].addTo(map);});
const sw=document.querySelector('.swipe');sw.replaceChild(leftSel,document.getElementById('leftName'));sw.appendChild(rightSel);sw.removeChild(document.getElementById('rightName'));
const pair=(D.swipe||[P.layers[0].id,P.layers[1]?P.layers[1].id:P.layers[0].id]);leftSel.value=pair[0];rightSel.value=pair[1];
function legend(){const on=[...ctl.querySelectorAll('input:checked')].map(i=>i.dataset.id);const items=P.layers.filter(l=>on.includes(l.id)||l.id==leftSel.value||l.id==rightSel.value).flatMap(l=>l.legend||[]);
 const seen=new Set();document.getElementById('legend').innerHTML=items.filter(([c,t])=>!seen.has(t)&&seen.add(t)).map(([c,t])=>`<span><i style="background:${c}"></i>${t}</span>`).join('');}
function clipAll(){const v=+document.getElementById('swipe').value/100;const s=map.getSize();const nw=map.containerPointToLayerPoint([0,0]);const x=nw.x+s.x*v;
 P.layers.forEach(l=>{const el=ov[l.id].getElement();if(!el)return;el.style.clip='';
  if(l.id==leftSel.value){if(!map.hasLayer(ov[l.id]))ov[l.id].addTo(map);const r=ov[l.id].getElement().getBoundingClientRect();const mr=map.getContainer().getBoundingClientRect();
   const cut=(mr.left+s.x*v)-r.left;el.style.clip=`rect(0px, ${Math.max(cut,0)}px, ${r.height}px, 0px)`;}
  else if(l.id==rightSel.value){if(!map.hasLayer(ov[l.id]))ov[l.id].addTo(map);const r=ov[l.id].getElement().getBoundingClientRect();const mr=map.getContainer().getBoundingClientRect();
   const cut=(mr.left+s.x*v)-r.left;el.style.clip=`rect(0px, ${r.width}px, ${r.height}px, ${Math.max(cut,0)}px)`;}
  else{const cb=ctl.querySelector(`input[data-id="${l.id}"]`);if(cb.checked){if(!map.hasLayer(ov[l.id]))ov[l.id].addTo(map);}else if(map.hasLayer(ov[l.id]))map.removeLayer(ov[l.id]);}});legend();}
ctl.addEventListener('change',clipAll);leftSel.onchange=clipAll;rightSel.onchange=clipAll;document.getElementById('swipe').oninput=clipAll;map.on('move zoom moveend zoomend resize',clipAll);setTimeout(clipAll,300);
// ---- charts (one axis each)
Chart.defaults.font.family='system-ui,-apple-system,Segoe UI,Roboto,sans-serif';Chart.defaults.font.size=12;Chart.defaults.color=css('--text-secondary');
const gridC=css('--border');const ax={grid:{color:gridC},border:{display:false}};
const T=D.trend;const yrs=[...new Set([...T.years,...T.projected_years])].sort();
new Chart(document.getElementById('trend'),{type:'line',data:{labels:yrs,datasets:[
 {label:'observed',data:yrs.map(y=>T.years.includes(y)?T.observed[T.years.indexOf(y)]:null),borderColor:css('--s1'),backgroundColor:css('--s1'),borderWidth:2,pointRadius:4,spanGaps:false},
 {label:'projected (linear trend)',data:yrs.map(y=>T.projected_years.includes(y)?T.projected[T.projected_years.indexOf(y)]:null),borderColor:css('--s2'),backgroundColor:css('--s2'),borderDash:[5,4],borderWidth:2,pointRadius:3,spanGaps:true}]},
 options:{interaction:{mode:'index',intersect:false},plugins:{tooltip:{callbacks:{label:c=>`${c.dataset.label}: ${c.parsed.y?.toLocaleString(undefined,{maximumFractionDigits:0})} km²`}}},scales:{x:ax,y:{...ax,title:{display:true,text:'km²'}}}}});
const R=D.runoff;new Chart(document.getElementById('runoff'),{type:'bar',data:{labels:R.T.map(t=>t+'-yr'),datasets:Object.entries(R.scen).map(([k,v])=>({label:P.labels[k]||k,data:v,
 backgroundColor:P.colors[k]||'#999',borderRadius:4,borderSkipped:'bottom'}))},options:{plugins:{tooltip:{callbacks:{label:c=>`${c.dataset.label}: ${c.parsed.y.toFixed(1)} Mm³`}}},scales:{x:{...ax,grid:{display:false}},y:{...ax,title:{display:true,text:'million m³'}}}}});
// ---- priority table + bar
const top=D.top_catchments;const pc={'Very high':'#b30000','High':'#f8b58b','Medium':'#facba6','Low':'#fde0c5'};
document.getElementById('tbl').innerHTML=`<table><thead><tr><th>#</th><th>Catchment</th><th>Area km²</th><th>Built-up now → 2035 %</th><th>Δ 100-yr runoff Mm³</th><th>Built on flood-prone 2035 km²</th><th>Priority</th></tr></thead><tbody>${
 top.map((r,i)=>`<tr><td>${i+1}</td><td>${r.name}</td><td>${r.area_km2.toFixed(0)}</td><td>${r.builtup_pct_now.toFixed(1)} → ${r.builtup_pct_future.toFixed(1)}</td><td>${r.dV_Mm3.toFixed(2)}</td><td>${r.exposed_future_km2.toFixed(2)}</td><td><span class="badge" style="background:${pc[r.priority_class]};color:${r.priority_class=='Very high'?'#fff':'#191919'}">${r.priority_class}</span></td></tr>`).join('')}</tbody></table>`;
new Chart(document.getElementById('topbar'),{type:'bar',data:{labels:top.map(r=>r.name),datasets:[{label:'Δ 100-yr runoff (Mm³)',data:top.map(r=>r.dV_Mm3),backgroundColor:css('--s2'),borderRadius:4}]},
 options:{indexAxis:'y',plugins:{legend:{display:false}},scales:{x:{...ax,title:{display:true,text:'million m³'}},y:{...ax,grid:{display:false}}}}});
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>{document.querySelectorAll('.tabs button').forEach(x=>x.classList.toggle('on',x==b));
 document.getElementById('tbl').style.display=b.dataset.t=='tbl'?'':'none';document.getElementById('topbar').style.display=b.dataset.t=='bar'?'':'none';});
// ---- validation
const V=D.validation;if(!V){document.getElementById('val').closest('.card').style.display='none';}if(V){const cls=['low','moderate','high','very_high'];new Chart(document.getElementById('val'),{type:'bar',data:{labels:['Low','Moderate','High','Very high'],datasets:[
 {label:'share of land area',data:cls.map(c=>100*V['share_of_area_in_'+c]),backgroundColor:'#bdbdbd',borderRadius:4},
 {label:'share of observed flood',data:cls.map(c=>100*V['share_of_flood_in_'+c]),backgroundColor:'#1f4e9c',borderRadius:4}]},
 options:{plugins:{tooltip:{callbacks:{label:c=>`${c.dataset.label}: ${c.parsed.y.toFixed(1)}%`}}},scales:{x:{...ax,grid:{display:false},title:{display:true,text:'HAND hazard class'}},y:{...ax,title:{display:true,text:'%'}}}}});
 document.getElementById('valtxt').textContent=`${(100*V.hit_rate_floodprone).toFixed(0)}% of the Sentinel-1 flood (${V.event_name||''} ${V.post_date||''}) lies on high/very-high hazard land, ${V.enrichment_floodprone.toFixed(1)}x more than chance.`;}
const E=D.exposure;if(E){const ys=[...new Set([...E.years,...Object.values(E.scen).flatMap(v=>v.years)])].sort();
 const ds=[{label:'observed',data:ys.map(y=>E.years.includes(y)?E.values[E.years.indexOf(y)]:null),borderColor:css('--s1'),backgroundColor:css('--s1'),borderWidth:2,pointRadius:3,spanGaps:false}];
 Object.entries(E.scen).forEach(([k,v])=>ds.push({label:P.labels[k]||k,data:ys.map(y=>y==E.years[E.years.length-1]?E.values[E.values.length-1]:(v.years.includes(y)?v.values[v.years.indexOf(y)]:null)),
  borderColor:P.colors[k]||'#999',backgroundColor:P.colors[k]||'#999',borderDash:[5,4],borderWidth:2,pointRadius:3,spanGaps:true}));
 new Chart(document.getElementById('exposure'),{type:'line',data:{labels:ys,datasets:ds},options:{interaction:{mode:'index',intersect:false},
  plugins:{tooltip:{callbacks:{label:c=>`${c.dataset.label}: ${c.parsed.y?.toFixed(2)} km²`}}},scales:{x:ax,y:{...ax,title:{display:true,text:'km²'}}}}});}
else{document.getElementById('expcard').style.display='none';}
if(D.events&&D.events.length){document.getElementById('evtbl').innerHTML=`<table><thead><tr><th>Event</th><th>S1 date</th><th>Flooded km²</th><th>On high/very-high hazard</th><th>Enrichment</th></tr></thead><tbody>${
 D.events.map(e=>`<tr><td>${e.name}</td><td>${e.post_date}</td><td>${e.flooded_km2.toFixed(1)}</td><td>${(100*e.hit_rate_floodprone).toFixed(0)}%</td><td>x${e.enrichment_floodprone.toFixed(1)}</td></tr>`).join('')}</tbody></table>`;}
document.getElementById('notes').innerHTML=(D.notes||[]).map(n=>`<p>${n}</p>`).join('');
</script></body></html>"""
