"""Part 2: global significance of the Jao Gap against a smooth null, with look-elsewhere control.

Test statistic.  For every hypothesis h = (slope s, position u0, width w) in a pre-declared
grid, project stars in the colour range 2.30 <= BP-RP < 2.70 onto u = M_G - s*(BP-RP - 2.5)
(so a straight sloped band becomes a narrow interval in u), count stars N_in in
[u0 - w/2, u0 + w/2], and predict the count from two sidebands of width L = 0.15 mag
separated from the window by g = 0.02 mag: N_exp = (w/2)(n_L/L + n_R/L). The local deficit
score is z_h = (N_exp - N_in)/sqrt(N_exp + Var N_exp). T = max_h z_h over the whole grid:
  s  in [-0.5, 2.0] step 0.05   (horizontal to steeper than the main sequence is not needed;
                                 this brackets every published locus slope by a wide margin)
  u0 in [9.60, 10.80] step 0.005
  w  in {0.03, 0.05, 0.08} mag
Because T maximises over the whole grid, its null distribution already contains the
look-elsewhere effect: p_global = P(T_null >= T_obs).

Smooth null.  A smoothed bootstrap along the main sequence: draw stars with replacement
from the full fetched box (1.8 <= BP-RP <= 3.2, 8 <= M_G <= 12; Poisson total), shift each
star's M_G by N(0, 0.12 mag) while holding its colour offset from the main-sequence ridge
fixed (colour' = ridge(M_G') + offset). This erases structure narrower than ~0.1 mag along
the sequence but keeps the luminosity function, ridge curvature, width and binary sequence.
A 0.05-mag, 20%-deep dip survives this smoothing only as a ~3% residual, which can only
inflate T_null, so the resulting p-values are conservative.
"""
import argparse
import numpy as np
from common import load, SELECTIONS, dump

FINE = 0.005
UMIN, UMAX = 8.6, 11.8
SLOPES = np.round(np.arange(-0.5, 2.0001, 0.05), 3)
U0 = (9.60, 10.80)
WIDTHS = (0.03, 0.05, 0.08)
G, L = 0.02, 0.15
JITTER = 0.12
CMIN, CMAX = 2.30, 2.70


def ridge_fn(df):
    """Main-sequence ridge colour as a smooth function of M_G (mode-seeking running median)."""
    mg_edges = np.arange(8.0, 12.01, 0.1)
    xc, yc = [], []
    for a, b in zip(mg_edges[:-1], mg_edges[1:]):
        c = df.bp_rp[(df.MG >= a) & (df.MG < b)].values
        if len(c) < 50:
            continue
        med = np.median(c)
        for _ in range(3):  # iterate a clipped median so the binary sequence does not pull it
            c2 = c[np.abs(c - med) < 0.15]
            med = np.median(c2)
        xc.append(0.5 * (a + b)); yc.append(med)
    coef = np.polyfit(xc, yc, 5)
    return lambda mg: np.polyval(coef, mg), np.array(xc), np.array(yc)


def scan(mg, col):
    """Return T and the argmax hypothesis, plus the z-map maximised over width."""
    m = (col >= CMIN) & (col < CMAX)
    mg, col = mg[m], col[m]
    nb = int(round((UMAX - UMIN) / FINE))
    wb = [int(round(w / FINE)) for w in WIDTHS]
    gb, lb = int(round(G / FINE)), int(round(L / FINE))
    best = (-np.inf, None)
    zmap = np.full((len(SLOPES), int(round((U0[1] - U0[0]) / FINE)) + 1), -np.inf)
    for i, s in enumerate(SLOPES):
        u = mg - s * (col - 2.5)
        idx = np.floor((u - UMIN) / FINE).astype(int)
        idx = idx[(idx >= 0) & (idx < nb)]
        cnt = np.bincount(idx, minlength=nb)
        cs = np.concatenate([[0], np.cumsum(cnt)])
        S = lambda a, b: cs[b] - cs[a]
        for w, k in zip(WIDTHS, wb):
            # window [j, j+k) in fine bins; centre u0 = UMIN + (j + k/2)*FINE
            j0 = int(round((U0[0] - UMIN) / FINE - k / 2))
            j = j0 + np.arange(zmap.shape[1])
            nin = S(j, j + k)
            nl = S(j - gb - lb, j - gb)
            nr = S(j + k + gb, j + k + gb + lb)
            nexp = 0.5 * (k / lb) * (nl + nr)
            var = (0.5 * k / lb) ** 2 * (nl + nr)
            z = (nexp - nin) / np.sqrt(np.maximum(nexp + var, 1.0))
            zmap[i] = np.maximum(zmap[i], z)
            jj = int(np.argmax(z))
            if z[jj] > best[0]:
                best = (float(z[jj]), {"slope": float(s), "u0": float(UMIN + (j[jj] + k / 2) * FINE),
                                       "width": w, "n_in": int(nin[jj]), "n_exp": float(nexp[jj]),
                                       "deficit_frac": float(1 - nin[jj] / nexp[jj])})
    return best, zmap


def null_sim(df, ridge, rng, n):
    off = df.bp_rp.values - ridge(df.MG.values)
    out_T = []
    N0 = len(df)
    for _ in range(n):
        k = rng.poisson(N0)
        ii = rng.integers(0, N0, k)
        mg = df.MG.values[ii] + rng.normal(0, JITTER, k)
        col = ridge(mg) + off[ii]
        out_T.append(scan(mg, col)[0][0])
    return np.array(out_T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsim", type=int, default=1000)
    ap.add_argument("--selection", default="clean")
    a = ap.parse_args()
    rng = np.random.default_rng(7031)
    df = SELECTIONS[a.selection](load())
    ridge, xc, yc = ridge_fn(df)
    (T, h), zmap = scan(df.MG.values, df.bp_rp.values)
    print(f"[{a.selection}] T_obs = {T:.2f} at {h}")
    Tn = null_sim(df, ridge, rng, a.nsim)
    p_emp = (1 + np.sum(Tn >= T)) / (1 + len(Tn))
    # Tail extrapolation: Gumbel fit to the null maxima (an assumption, reported as such)
    from scipy.stats import gumbel_r, norm
    loc, scale = gumbel_r.fit(Tn)
    p_gumbel = gumbel_r.sf(T, loc, scale)
    z_gumbel = norm.isf(p_gumbel) if p_gumbel > 0 else np.inf
    # conservative alternative: Gaussian tail with the null's empirical mean/sd
    p_gauss_tail = norm.sf(T, Tn.mean(), Tn.std())
    res = {"selection": a.selection, "n_stars_colour_range": int(((df.bp_rp >= CMIN) & (df.bp_rp < CMAX)).sum()),
           "T_obs": T, "best_hypothesis": h, "nsim": len(Tn),
           "T_null_quantiles": {q: float(np.percentile(Tn, q)) for q in (50, 90, 95, 99, 99.9)},
           "T_null_max": float(Tn.max()), "T_null_mean": float(Tn.mean()), "T_null_sd": float(Tn.std()),
           "p_global_empirical_upper": p_emp,
           "gumbel": {"loc": loc, "scale": scale, "p": p_gumbel, "z_equiv": z_gumbel},
           "p_gauss_tail_of_null": float(p_gauss_tail),
           "grid": {"slopes": [float(SLOPES[0]), float(SLOPES[-1]), 0.05], "u0": U0,
                    "widths": WIDTHS, "fine_bin": FINE, "sideband_gap": G, "sideband_len": L},
           "null": {"jitter_mag": JITTER, "ridge_poly_deg": 5}}
    print({k: v for k, v in res.items() if k not in ("grid", "null")})
    dump(res, f"results/significance_{a.selection}.json")
    np.save(f"results/zmap_{a.selection}.npy", zmap)
    np.save(f"results/Tnull_{a.selection}.npy", Tn)


if __name__ == "__main__":
    main()
