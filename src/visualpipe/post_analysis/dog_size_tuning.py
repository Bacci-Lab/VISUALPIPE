"""
Size-tuning fits per contrast with a difference-of-Gaussians (DoG) model on
SINGLE-TRIAL responses, fit-quality filtering, and a surround suppression
index (SSI) for every good fit.

Model (Sceniak et al. 1999; Gaussians integrated over a patch of diameter d):
    R(d) = R0 + Ke * erf(d / a) - Ki * erf(d / b),   b > a
Parameterised internally as b = a * k (k > 1) and Ki = Ke * w.

The fit uses every trial (least squares on single trials, computed exactly
from the trial means weighted by trial count). Fit quality:
  - p_tuning : F-test, DoG vs a flat line, on single trials
  - r2       : fitted curve vs the TRIAL-MEAN responses (comparable to
               published thresholds)
  - fitted peak not far above the largest measured mean response

Input: mag_trial_indiv[group][protocol] from process_group()
       -> (n_neurons, n_trials) array, NaN-padded where sessions have fewer
          trials.
"""
import re
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import erf
from scipy.stats import f as f_dist
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def dog(d, ke, a, ki, b, r0=0.0):
    """DoG size-tuning curve in natural parameters."""
    d = np.asarray(d, dtype=float)
    return r0 + ke * erf(d / a) - ki * erf(d / b)


def _dog(d, ke, a, w, k):         return dog(d, ke, a, ke * w, a * k, 0.0)
def _dog_r0(d, ke, a, w, k, r0):  return dog(d, ke, a, ke * w, a * k, r0)


# ----------------------------------------------------------------------------
# Data organisation
# ----------------------------------------------------------------------------
def protocol_map_from_names(protocol_names, pattern):
    """Regex with named groups 'size' and 'contrast', adapt to your names, e.g.
    r"size-tuning-(?P<size>\\d+)-(?P<contrast>[\\d.]+)" """
    out = {}
    for p in protocol_names:
        m = re.search(pattern, p)
        if m:
            out[p] = (float(m.group("size")), float(m.group("contrast")))
    return out


def build_trial_cube(mag_trial, protocol_map, sizes, contrasts):
    """
    mag_trial : dict protocol -> (n_neurons, n_trials)   (= mag_trial_indiv[group])
    Returns array (n_neurons, n_contrasts, n_sizes, max_trials), NaN-padded.
    """
    sizes, contrasts = list(sizes), list(contrasts)
    arrs = {p: np.atleast_2d(np.asarray(mag_trial[p], float))
            for p in protocol_map if p in mag_trial}
    missing = [p for p in protocol_map if p not in mag_trial]
    if missing:
        print(f"warning: {len(missing)} protocols not found, e.g. {missing[:3]}")
    n_neurons = next(iter(arrs.values())).shape[0]
    max_t = max(a.shape[1] for a in arrs.values())
    cube = np.full((n_neurons, len(contrasts), len(sizes), max_t), np.nan)
    for p, a in arrs.items():
        d, c = protocol_map[p]
        cube[:, contrasts.index(c), sizes.index(d), :a.shape[1]] = a
    return cube


# ----------------------------------------------------------------------------
# Fit one size-tuning curve
# ----------------------------------------------------------------------------
def fit_size_tuning(sizes, trial_resp, fit_baseline=False,
                    a_bounds=(1.0, 100.0), k_bounds=(1.05, 20.0),
                    w_bounds=(0.0, 2.0)):
    """
    sizes      : (n_sizes,)
    trial_resp : (n_sizes, n_trials) single-trial responses (NaN = missing),
                 or (n_sizes,) trial means.
    Returns dict with ke, a, ki, b, r0, r2 (vs trial means), p_tuning
    (DoG vs flat line on single trials), n_points, success.
    """
    d = np.asarray(sizes, float)
    Y = np.asarray(trial_resp, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    n_j = np.sum(np.isfinite(Y), axis=1).astype(float)   # trials per size
    with np.errstate(invalid="ignore"):
        ybar = np.nanmean(Y, axis=1)                      # trial-mean tuning curve
    ssw = np.nansum((Y - ybar[:, None]) ** 2)             # within-size scatter
    y_all = Y[np.isfinite(Y)]
    n = len(y_all)

    out = dict(ke=np.nan, a=np.nan, ki=np.nan, b=np.nan, r0=np.nan,
               r2=np.nan, p_tuning=np.nan, n_points=n, success=False)
    if np.any(n_j == 0) or not np.all(np.isfinite(ybar)) or ybar.max() <= 0 or n < 6:
        return out

    ymax = np.abs(ybar).max()
    func = _dog_r0 if fit_baseline else _dog
    lo = [0.0, a_bounds[0], w_bounds[0], k_bounds[0]] + ([-ymax] if fit_baseline else [])
    hi = [20 * ymax, a_bounds[1], w_bounds[1], k_bounds[1]] + ([ymax] if fit_baseline else [])

    # Least squares on single trials == weighted fit to the means (weights n_j):
    #   SSE_trials = SSW + sum_j n_j * (ybar_j - f(d_j))^2
    sigma = 1.0 / np.sqrt(n_j)
    best, best_sse = None, np.inf
    for a0 in (5.0, 15.0, 30.0):
        for k0 in (2.0, 5.0):
            for w0 in (0.3, 0.8):
                shape = _dog(d, 1.0, a0, w0, k0)
                p0 = [ybar.max() / max(shape.max(), 1e-9), a0, w0, k0]
                p0 += [0.0] if fit_baseline else []
                p0 = np.clip(p0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
                try:
                    popt, _ = curve_fit(func, d, ybar, p0=p0, bounds=(lo, hi),
                                        sigma=sigma, maxfev=10000)
                except (RuntimeError, ValueError):
                    continue
                sse = ssw + np.sum(n_j * (ybar - func(d, *popt)) ** 2)
                if sse < best_sse:
                    best, best_sse = popt, sse
    if best is None:
        return out

    # F-test vs flat line on single trials
    p_model = len(best)
    sse_flat = np.sum((y_all - y_all.mean()) ** 2)
    df1, df2 = p_model - 1, n - p_model
    p_tuning = np.nan
    if df2 > 0 and best_sse > 0:
        F = max(sse_flat - best_sse, 0.0) / df1 / (best_sse / df2)
        p_tuning = float(f_dist.sf(F, df1, df2))

    # R2 against the trial-mean curve
    sst_mean = np.sum((ybar - ybar.mean()) ** 2)
    r2 = 1 - np.sum((ybar - func(d, *best)) ** 2) / sst_mean if sst_mean > 0 else np.nan

    ke, a, w, k = best[:4]
    out.update(ke=ke, a=a, ki=ke * w, b=a * k,
               r0=best[4] if fit_baseline else 0.0,
               r2=r2, p_tuning=p_tuning, success=True)
    return out


def fitted_curve(fit, sizes, n_points=500):
    """Fitted response on a fine grid spanning the TESTED range only."""
    d = np.asarray(sizes, float)
    dd = np.linspace(d.min(), d.max(), n_points)
    return dd, dog(dd, fit["ke"], fit["a"], fit["ki"], fit["b"], fit["r0"])


def classify_fit(fit, sizes, ybar, r2_min=0.3, alpha=0.05, peak_factor=1.5):
    """
    'good' : DoG beats a flat line on single trials (p < alpha), R2 vs trial
             means >= r2_min, fitted peak positive and <= peak_factor x max
             mean response
    'bad'  : everything else, including responses too weak or noisy for the
             DoG to beat a flat line, and conditions with no positive mean
             response (nothing to fit)
    """
    ybar = np.asarray(ybar, float)
    if not fit["success"] or not np.isfinite(fit["r2"]):
        return "bad"
    _, yy = fitted_curve(fit, sizes)
    if (fit["p_tuning"] < alpha and fit["r2"] >= r2_min
            and 0 < yy.max() <= peak_factor * ybar.max()):
        return "good"
    return "bad"


# ----------------------------------------------------------------------------
# Fit all neurons x contrasts, and compute SSI from each fit
# ----------------------------------------------------------------------------
def fit_population(trial_cube, sizes, contrasts, fit_baseline=False,
                   r2_min=0.3, alpha=0.05, peak_factor=1.5,
                   group=None, clip_ssi=True):
    """
    trial_cube : (n_neurons, n_contrasts, n_sizes, n_trials) from build_trial_cube
                 (a (n_neurons, n_contrasts, n_sizes) array of means also works)
    One row per neuron x contrast with DoG parameters, status, and
        pref_size      : diameter of the fitted peak (within tested range)
        R_pref         : fitted response at pref_size
        R_largest      : fitted response at the largest size
        SSI            : (R_pref - R_largest) / R_pref   (good fits only)
        surround_ratio : Ki / Ke
        R_<size>       : trial-mean response at each size
    Weak responses need no separate threshold: if they are too small relative
    to trial-to-trial noise, the DoG does not beat a flat line and the fit is
    'bad'.
    """
    sizes = np.asarray(sizes, float)
    cube = np.asarray(trial_cube, float)
    if cube.ndim == 3:
        cube = cube[..., None]
    with np.errstate(invalid="ignore"):
        means = np.nanmean(cube, axis=-1)               # (neurons, contrasts, sizes)
    rows = []
    for i in range(cube.shape[0]):
        for k, c in enumerate(contrasts):
            ybar = means[i, k]
            fit = fit_size_tuning(sizes, cube[i, k], fit_baseline)
            status = classify_fit(fit, sizes, ybar, r2_min, alpha, peak_factor)

            row = dict(group=group, neuron=i, contrast=c, status=status, **fit,
                       surround_ratio=fit["ki"] / fit["ke"] if fit["ke"] else np.nan,
                       pref_size=np.nan, R_pref=np.nan, R_largest=np.nan,
                       SSI=np.nan)
            if status == "good":
                dd, yy = fitted_curve(fit, sizes)
                j = np.argmax(yy)
                ssi = (yy[j] - yy[-1]) / yy[j]
                row.update(pref_size=dd[j], R_pref=yy[j], R_largest=yy[-1],
                           SSI=float(np.clip(ssi, 0, 1)) if clip_ssi else ssi)
            row.update({f"R_{d:g}": v for d, v in zip(sizes, ybar)})
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# QC plot
# ----------------------------------------------------------------------------
def plot_neuron_fits(fits, neuron, sizes, contrasts, group=None, ax=None,
                     trial_cube=None):
    """Trial means (dots) and DoG fits per contrast. Pass the group's
    trial_cube to also show single trials (small faint dots)."""
    df = fits[fits.neuron == neuron]
    if group is not None:
        df = df[df.group == group]
    ax = ax or plt.subplots(figsize=(5, 4))[1]
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(contrasts)))
    for k, (col, c) in enumerate(zip(colors, contrasts)):
        r = df[df.contrast == c].iloc[0]
        if trial_cube is not None:
            T = trial_cube[neuron, k]
            for j, d in enumerate(sizes):
                ax.plot(np.full(T.shape[-1], d) + (k - 2) * 0.6, T[j], ".",
                        color=col, alpha=0.25, ms=3)
        ax.plot(sizes, [r[f"R_{d:g}"] for d in sizes], "o", color=col)
        if r.success:
            dd, yy = fitted_curve(r, sizes)
            ls = "-" if r.status == "good" else ":"
            lab = f"c={c:g} ({r.status}, R²={r.r2:.2f}"
            lab += f", SSI={r.SSI:.2f})" if r.status == "good" else ")"
            ax.plot(dd, yy, ls, color=col, label=lab)
    ax.set_xlabel("Patch diameter (°)")
    ax.set_ylabel("Response")
    ax.set_title(f"{group or ''} neuron {neuron}")
    ax.legend(fontsize=6, frameon=False)
    return ax


# ----------------------------------------------------------------------------
# QC: fits closest to the R2 threshold
# ----------------------------------------------------------------------------
def plot_near_threshold(fits, sizes, contrasts, trial_cubes=None,
                        r2_threshold=0.3, n=10, side="both", ncols=5,
                        only_r2_decides=True, alpha=0.05, peak_factor=1.5,
                        save_path=None):
    """
    Plot up to n neuron x contrast fits whose R2 is closest to r2_threshold,
    one panel each, to judge by eye whether the threshold is sensible.

    fits         : DataFrame from fit_population (one or several groups)
    trial_cubes  : optional dict group -> trial cube (from build_trial_cube),
                   to show single trials as faint dots
    side         : 'both'  -> closest on either side of the threshold
                   'above' -> just above (kept, if the other criteria pass)
                   'below' -> just below (rejected for R2)
    only_r2_decides : if True (default), only fits that pass the F-test
                   (p_tuning < alpha) and the peak check (same alpha and
                   peak_factor as in fit_population) are shown, so the R2
                   threshold alone decides between good and bad
    save_path    : optional file path to save the figure
    Returns the selected rows of `fits`.
    """
    df = fits[fits.success & np.isfinite(fits.r2)].copy()
    if only_r2_decides:
        def _other_criteria_ok(r):
            if not (r.p_tuning < alpha):
                return False
            _, yy = fitted_curve(r, sizes)
            ymax = np.nanmax([r[f"R_{d:g}"] for d in sizes])
            return 0 < yy.max() <= peak_factor * ymax
        df = df[df.apply(_other_criteria_ok, axis=1)]
    if side == "above":
        df = df[df.r2 >= r2_threshold]
    elif side == "below":
        df = df[df.r2 < r2_threshold]
    df["dist"] = (df.r2 - r2_threshold).abs()
    sel = df.nsmallest(n, "dist").sort_values("r2")
    if sel.empty:
        print("No fits to plot.")
        return sel
    print(f"{len(sel)} fits shown, R² from {sel.r2.min():.2f} to {sel.r2.max():.2f} "
          f"(threshold {r2_threshold}). "
          f"{(df.r2 < r2_threshold).sum()} of {len(df)} candidate fits fall below it.")

    sizes = list(sizes)
    contrasts = list(contrasts)
    nrows = int(np.ceil(len(sel) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.2 * nrows),
                             squeeze=False)
    for ax, (_, r) in zip(axes.flat, sel.iterrows()):
        k = contrasts.index(r.contrast)
        # single trials
        if trial_cubes is not None and r.group in trial_cubes:
            T = trial_cubes[r.group][int(r.neuron), k]
            for j, d in enumerate(sizes):
                ax.plot(np.full(T.shape[-1], d), T[j], ".", color="0.6",
                        alpha=0.5, ms=3)
        # trial means and fit
        ax.plot(sizes, [r[f"R_{d:g}"] for d in sizes], "o", color="k", ms=5)
        dd, yy = fitted_curve(r, sizes)
        color = "tab:blue" if r.status == "good" else "tab:red"
        ax.plot(dd, yy, "-", color=color, lw=2)
        ax.axhline(0, color="0.8", lw=0.8, zorder=0)
        ssi = f", SSI={r.SSI:.2f}" if np.isfinite(r.SSI) else ""
        ax.set_title(f"{r.group or ''} neuron {int(r.neuron)}, c={r.contrast:g}\n"
                     f"R²={r.r2:.2f}, p={r.p_tuning:.1g}, {r.status}{ssi}",
                     fontsize=8, color=color)
        ax.set_xlabel("Diameter (°)", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(sel):]:
        ax.axis("off")
    fig.suptitle(f"Fits closest to R² = {r2_threshold} "
                 f"(blue = good, red = bad; grey = single trials)", fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return sel.drop(columns="dist")


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------
def save_fits_excel(fits, path, sizes, n_points=None):
    """
    Save the fits to one Excel file with these sheets:
      All_fits      : every neuron x contrast row (parameters, R2, p, status,
                      SSI, preferred size, trial-mean responses)
      Good_fits     : only rows with status == 'good'
      Summary       : per group x contrast: number of fits, good, bad, % good,
                      SSI mean, SEM, median; preferred size median
      SSI_<group>   : one sheet per group, neurons x contrasts (SSI, NaN if
                      not a good fit) -- same layout as save_ssi_to_excel
      Fitted_curves : fitted response at each tested size (good fits only),
                      and on a fine grid of n_points sizes if n_points is set
    """
    sizes = list(sizes)
    cols_first = ["group", "neuron", "contrast", "status", "SSI", "pref_size",
                  "R_pref", "R_largest", "r2", "p_tuning", "ke", "a", "ki", "b",
                  "r0", "surround_ratio", "n_points", "success"]
    resp_cols = [f"R_{d:g}" for d in sizes]
    order = [c for c in cols_first if c in fits.columns] + \
            [c for c in resp_cols if c in fits.columns] + \
            [c for c in fits.columns if c not in cols_first + resp_cols]
    all_fits = fits[order].copy()
    good = all_fits[all_fits.status == "good"]

    # summary per group x contrast
    def _summ(g):
        s = g.loc[g.status == "good", "SSI"].dropna()
        return pd.Series({
            "n_fits": len(g),
            "n_good": int((g.status == "good").sum()),
            "n_bad": int((g.status == "bad").sum()),
            "pct_good": 100 * (g.status == "good").mean(),
            "SSI_mean": s.mean(),
            "SSI_sem": s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else np.nan,
            "SSI_median": s.median(),
            "pref_size_median": g.loc[g.status == "good", "pref_size"].median(),
        })
    summary = all_fits.groupby(["group", "contrast"], dropna=False).apply(_summ).reset_index()

    # fitted curves of good fits
    curve_rows = []
    grid = np.asarray(sizes, float) if n_points is None else \
        np.linspace(min(sizes), max(sizes), n_points)
    for _, r in good.iterrows():
        yy = dog(grid, r.ke, r.a, r.ki, r.b, r.r0)
        row = {"group": r.group, "neuron": r.neuron, "contrast": r.contrast}
        row.update({f"fit_{x:g}": v for x, v in zip(grid, yy)})
        curve_rows.append(row)
    curves = pd.DataFrame(curve_rows)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        all_fits.to_excel(writer, sheet_name="All_fits", index=False)
        good.to_excel(writer, sheet_name="Good_fits", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)
        for grp, g in all_fits.groupby("group", dropna=False):
            wide = g.pivot(index="neuron", columns="contrast", values="SSI")
            wide.columns = [f"SSI_contrast_{c:g}" for c in wide.columns]
            name = f"SSI_{grp}"[:31]          # Excel limits sheet names to 31 chars
            wide.to_excel(writer, sheet_name=name)
        curves.to_excel(writer, sheet_name="Fitted_curves", index=False)
    print(f"Saved {len(all_fits)} fits ({len(good)} good) to {path}")
