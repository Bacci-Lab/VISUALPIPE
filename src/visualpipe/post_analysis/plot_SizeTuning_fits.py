"""
Population-average size tuning per contrast, read from the Excel file written
by dog_size_tuning.save_fits_excel().

For each contrast (one panel each) and each group:
  - dots +/- SEM : mean raw (trial-averaged) response of the good cells at
                   each tested size (columns R_5, R_10, ... of Good_fits)
  - line +/- SEM : mean of the same cells' fitted DoG curves, rebuilt from the
                   saved parameters (ke, a, ki, b, r0) on a fine size grid

Only good fits are used, so each panel can contain a different set of cells;
the number of cells is given in the legend.
"""
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import erf
from scipy.stats import mannwhitneyu


def dog(d, ke, a, ki, b, r0=0.0):
    """DoG size-tuning curve: R0 + Ke*erf(d/a) - Ki*erf(d/b)."""
    d = np.asarray(d, dtype=float)
    return r0 + ke * erf(d / a) - ki * erf(d / b)


def _sem(x, axis=0):
    x = np.asarray(x, float)
    n = np.sum(np.isfinite(x), axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanstd(x, axis=axis, ddof=1) / np.sqrt(n)


def plot_average_fits(excel_path, sheet="Good_fits", normalize=None,
                      group_colors=None, n_points=200, save_path=None):
    """
    excel_path : Excel file from save_fits_excel
    normalize  : None    -> raw responses (attr units, e.g. z-score)
                 'max'   -> (as in Keller et al. 2020) each cell's raw responses
                            and fits divided by that cell's largest raw mean
                            response over ALL sizes x contrasts (taken from the
                            All_fits sheet, bad fits included). Values are <= 1,
                            the denominator is always a strong response, and
                            the drop in response at low contrast is kept.
                            Cells whose largest response is <= 0 are dropped.
                 'peak'  -> each cell's raw responses and fit divided by its
                            fitted peak (R_pref) at that contrast. Unstable:
                            a cell with a fitted peak near 0 can dominate the
                            mean. Kept for comparison only.
    group_colors : dict group -> color, e.g. {"WT": "#BB81BE", "KO": "#568B86"}
                   (any matplotlib color: name, hex code or RGB tuple).
                   A group missing from the dict gets the next matplotlib
                   default color and a printed warning.
    save_path  : optional file path to save the figure
    Returns a DataFrame with the plotted means and SEMs.
    """
    df = pd.read_excel(excel_path, sheet_name=sheet)
    if "status" in df.columns:
        df = df[df.status == "good"]
    if df.empty:
        raise ValueError(f"No good fits in sheet '{sheet}' of {excel_path}")

    # tested sizes from the R_<size> columns
    size_cols = [c for c in df.columns if re.fullmatch(r"R_[\d.]+", str(c))]
    sizes = np.array(sorted(float(c[2:]) for c in size_cols))
    size_cols = [f"R_{s:g}" for s in sizes]
    grid = np.linspace(sizes.min(), sizes.max(), n_points)

    if normalize == "max":
        # each cell's largest raw mean response over all sizes x contrasts
        all_fits = pd.read_excel(excel_path, sheet_name="All_fits")
        all_fits["group"] = all_fits["group"].astype(str)
        cell_max = (all_fits.assign(_m=all_fits[size_cols].max(axis=1))
                    .groupby(["group", "neuron"])._m.max())
        df = df.assign(group=df.group.astype(str))
        df["cell_max"] = [cell_max.get((g, n), np.nan)
                          for g, n in zip(df.group, df.neuron)]
        n_drop = int((~(df.cell_max > 0)).sum())
        if n_drop:
            print(f"Dropped {n_drop} fits from cells with no positive response")
        df = df[df.cell_max > 0]
    elif normalize not in (None, "peak"):
        raise ValueError("normalize must be None, 'max' or 'peak'")

    contrasts = sorted(df.contrast.unique())
    groups = list(dict.fromkeys(df.group.astype(str)))   # keep file order
    group_colors = group_colors or {}
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {}
    for i, g in enumerate(groups):
        if g in group_colors:
            colors[g] = group_colors[g]
        else:
            colors[g] = cycle[i % len(cycle)]
            print(f"No color given for group '{g}', using {colors[g]}")

    fig, axes = plt.subplots(1, len(contrasts), figsize=(3.6 * len(contrasts), 3.6),
                             sharex=True, sharey=(normalize == "max"),
                             squeeze=False)
    axes = axes[0]
    rows = []
    for ax, c in zip(axes, contrasts):
        for g in groups:
            sub = df[(df.contrast == c) & (df.group.astype(str) == g)]
            if sub.empty:
                continue
            raw = sub[size_cols].to_numpy(float)                    # cells x sizes
            fit = np.array([dog(grid, r.ke, r.a, r.ki, r.b, r.r0)   # cells x grid
                            for r in sub.itertuples()])
            if normalize == "max":
                denom = sub.cell_max.to_numpy(float)[:, None]
                raw, fit = raw / denom, fit / denom
            elif normalize == "peak":
                peak = sub.R_pref.to_numpy(float)[:, None]
                raw, fit = raw / peak, fit / peak

            raw_m, raw_s = np.nanmean(raw, axis=0), _sem(raw)
            fit_m, fit_s = np.nanmean(fit, axis=0), _sem(fit)
            col = colors[g]
            ax.errorbar(sizes, raw_m, yerr=raw_s, fmt="o", color=col, ms=5,
                        capsize=3, label=f"{g} data (n={len(sub)})")
            # fit SEM: shaded band with dashed edges, so it stays visible even
            # when it is narrow (many cells); drawn before the mean line
            ax.fill_between(grid, fit_m - fit_s, fit_m + fit_s, color=col,
                            alpha=0.35, lw=0, label=f"{g} fit ± SEM")
            ax.plot(grid, fit_m - fit_s, "--", color=col, lw=0.8)
            ax.plot(grid, fit_m + fit_s, "--", color=col, lw=0.8)
            ax.plot(grid, fit_m, "-", color=col, lw=1.5, label=f"{g} fit (mean)")
            for s, m, e in zip(sizes, raw_m, raw_s):
                rows.append(dict(group=g, contrast=c, size=s, n_cells=len(sub),
                                 raw_mean=m, raw_sem=e,
                                 fit_mean=np.interp(s, grid, fit_m),
                                 fit_sem=np.interp(s, grid, fit_s)))
        ax.axhline(0, color="0.8", lw=0.8, zorder=0)
        ax.set_title(f"Contrast {c:g}")
        ax.set_xlabel("Patch diameter (°)")
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel({"max": "Response (normalized to cell max)",
                        "peak": "Response (normalized to fitted peak)"}.get(normalize, "Response"))
    fig.suptitle("Good fits: mean raw response (dots ± SEM) and mean DoG fit "
                 "(line ± SEM)", fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return pd.DataFrame(rows)

def plot_SSI_contrasts(excel_path, contrasts, group_colors=None, stat="median",
                       n_boot=2000, save_path=None):
    """
    Plot the surround suppression index (SSI) as a function of contrast, per group.

    excel_path   : Excel file from save_fits_excel (uses the SSI_<group> sheets;
                   NaN = not a good fit at that contrast)
    contrasts    : list of contrasts to plot, e.g. [0.05, 0.11, 0.22, 0.47, 1.0]
    group_colors : dict group -> color, e.g. {"WT": "black", "KO": "#FDBF8A"}.
                   The groups plotted are the keys of this dict, in this order.
    stat         : 'median' (default) -> median with 95% bootstrap CI.
                   Robust to the few cells with a tiny fitted peak, whose SSI
                   can be huge.
                   'mean' -> mean +/- SEM
    n_boot       : bootstrap resamples for the CI of the median
    save_path    : optional file path to save the figure
    Returns a DataFrame with n, centre, error bounds and the Mann-Whitney p
    (first group vs second) at each contrast.
    """
    if not group_colors:
        raise ValueError('Give group_colors, e.g. {"WT": "black", "KO": "#FDBF8A"}')
    groups = list(group_colors)
    sheets = pd.read_excel(excel_path, sheet_name=[f"SSI_{g}" for g in groups])
    rng = np.random.default_rng(0)

    rows = []
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for g in groups:
        df = sheets[f"SSI_{g}"]
        centre, lo, hi = [], [], []
        for c in contrasts:
            col = f"SSI_contrast_{c:g}"           # same naming as save_fits_excel
            if col not in df.columns:
                raise ValueError(f"{col} not in sheet SSI_{g}. Columns: {list(df.columns)}")
            x = df[col].dropna().to_numpy(float)
            if len(x) == 0:
                m = l = h = np.nan
            elif stat == "median":
                m = np.median(x)
                boots = np.median(rng.choice(x, (n_boot, len(x))), axis=1)
                l, h = np.percentile(boots, [2.5, 97.5])
            else:
                m = x.mean()
                s = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
                l, h = m - s, m + s
            centre.append(m); lo.append(l); hi.append(h)
            rows.append(dict(group=g, contrast=c, n=len(x), centre=m, err_low=l, err_high=h))
        centre, lo, hi = map(np.array, (centre, lo, hi))
        ax.errorbar(contrasts, centre, yerr=[centre - lo, hi - centre], fmt="-o",
                    color=group_colors[g], capsize=3, label=g)

    out = pd.DataFrame(rows)
    # Mann-Whitney test between the first two groups at each contrast
    if len(groups) >= 2:
        a, b = (sheets[f"SSI_{g}"] for g in groups[:2])
        out["p_mannwhitney"] = np.nan
        for c in contrasts:
            col = f"SSI_contrast_{c:g}"
            xa, xb = a[col].dropna(), b[col].dropna()
            if len(xa) and len(xb):
                p = mannwhitneyu(xa, xb, alternative="two-sided").pvalue
                out.loc[out.contrast == c, "p_mannwhitney"] = p

    ax.set_xscale("log")
    ax.set_xticks(contrasts)
    ax.set_xticklabels([f"{c:g}" for c in contrasts])
    ax.minorticks_off()
    ax.set_xlabel("Contrast")
    ax.set_ylabel(f"Surround suppression index ({stat}"
                  f"{' ± 95% CI' if stat == 'median' else ' ± SEM'})")
    ax.legend(frameon=False)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return out


if __name__ == "__main__":
    # ------------------------------ INPUTS ------------------------------ #
    excel_path = r"Z:\raw-imaging\Nathan\PYR\Visualpipe_postanalysis\size-tuning-log\Analysis\size-tuning-fitted_DoG_fits_z_scores.xlsx"
    normalize = "max"         # None (raw), 'max' (Keller-style) or 'peak'
    group_colors = {
    "WT": "#000000",
    "KO": "#FFBF8C"}
    # -------------------------------------------------------------------- #
    out_dir = os.path.dirname(excel_path)
    base = os.path.splitext(os.path.basename(excel_path))[0]
    suffix = f"_norm-{normalize}" if normalize else ""
    """summary = plot_average_fits(
        excel_path, normalize=normalize, group_colors=group_colors,
        save_path=os.path.join(out_dir, f"{base}_average_per_contrast{suffix}.jpeg"))
    summary.to_excel(os.path.join(out_dir, f"{base}_average_per_contrast{suffix}.xlsx"),
                     index=False)"""
    plt.show()


    
    stats_table = plot_SSI_contrasts(excel_path, [0.05, 0.11, 0.22, 0.47, 1],
                                 group_colors={"WT": "black", "KO": "#FDBF8A"},
                                 save_path=os.path.join(out_dir, f"{base}_SSI_per_contrast{suffix}.jpeg"))
    print(stats_table)

    fits = pd.read_excel(excel_path, sheet_name="All_fits")
    good = fits[fits.status == "good"]
    edge = good.pref_size >= 70

    print(good.assign(edge=edge).groupby(["group", "contrast"]).edge.agg(["sum", "mean"]))

    if {"mouse", "session"}.issubset(good.columns):
        print(good[edge].groupby(["group", "mouse", "session"]).size())
    else:
        print("No mouse/session columns in this file: refit after adding neuron_info to see where these cells come from.")