"""Parts 3-4: parametric fit of the gap locus and depth, and their dependence on
metallicity proxies.

Model (binned Poisson likelihood):
    mu = B * [1 - A * exp(-(M - Mgap)^2 / (2 sigma^2))]
  2D (colour c in [2.30, 2.70) x M_G in [9.40, 11.00), cells 0.02 x 0.01 mag):
    Mgap(c) = m0 + s (c - 2.5);  log B = sum_{k<=4, l<=2} beta_kl P_k(x_M) P_l(x_c)
  1D (along the main sequence, for stars in a band of fixed colour offset from the ridge;
      M_G in [9.40, 11.00), 0.01-mag bins):
    Mgap = m0;  log B = sum_{k<=5} beta_k P_k(x_M)
A smooth background of this order cannot mimic a ~0.05-mag feature, so A (fractional depth
at the locus centre), sigma (Gaussian width), m0 and s are fitted jointly with it.
Bounds: m0 in [9.8, 10.7], s in [-0.5, 2.0], sigma in [0.005, 0.15] mag, A in (0, 1).
Analytic gradients; L-BFGS-B; multi-start in m0 for every fit to the real data.

Uncertainties: multinomial bootstrap of the binned counts (== resampling stars) and a
Monte Carlo re-draw of parallax/G/BP/RP from catalogue errors, each refit.

Part 4 subsamples:
  * 'offset' (photometric metallicity proxy): colour offset from the main-sequence ridge at
    fixed M_G, quintiles; each is a thin band parallel to the ridge, so it is fitted in 1D
    along the sequence (the gap's M_G where it crosses that band, its depth and width).
  * 'vtan' (kinematic age/metallicity proxy, independent of photometry): tangential velocity
    terciles, fitted with the full 2D model (slope free).
"""
import argparse
import numpy as np
from numpy.polynomial import legendre as Lg
from scipy.optimize import minimize
from common import load, SELECTIONS, dump
from significance import ridge_fn

C0, C1, DC = 2.30, 2.70, 0.02
M0, M1, DM = 9.40, 11.00, 0.01
rng = np.random.default_rng(424242)
CE = np.arange(C0, C1 + 1e-9, DC); ME = np.arange(M0, M1 + 1e-9, DM)
CC = 0.5 * (CE[1:] + CE[:-1]); MC = 0.5 * (ME[1:] + ME[:-1])
xM = 2 * (MC - M0) / (M1 - M0) - 1
xC = 2 * (CC - C0) / (C1 - C0) - 1
leg = lambda x, k: Lg.legval(x, np.eye(k + 1)[k])


class Model:
    """Generic binned dip model over flattened cells."""

    def __init__(self, dim):
        self.dim = dim
        if dim == 2:
            mm, cc = np.meshgrid(MC, CC)  # (nC, nM)
            self.M = mm.ravel(); self.dc = (cc - 2.5).ravel()
            xm, xc = np.meshgrid(xM, xC)
            self.Phi = np.stack([leg(xm, k) * leg(xc, l) for k in range(5) for l in range(3)], -1).reshape(-1, 15)
        else:
            self.M = MC.copy(); self.dc = np.zeros_like(MC)
            self.Phi = np.stack([leg(xM, k) for k in range(6)], 1)
        self.nb = self.Phi.shape[1]
        self.bounds = [(None, None)] * self.nb + [(9.8, 10.7)] + \
            ([(-0.5, 2.0)] if dim == 2 else []) + [(-9, 9), (np.log(0.005), np.log(0.15))]

    def unpack(self, t):
        b = t[:self.nb]
        if self.dim == 2:
            m0, s, la, ls = t[self.nb:]
        else:
            (m0, la, ls), s = t[self.nb:], 0.0
        return b, m0, s, la, ls

    def nll_grad(self, t, H):
        b, m0, s, la, ls = self.unpack(t)
        A = 1 / (1 + np.exp(-la)); sig = np.exp(ls)
        B = np.exp(np.clip(self.Phi @ b, -30, 30))
        z = (self.M - (m0 + s * self.dc)) / sig
        g = np.exp(-0.5 * z * z)
        D = 1 - A * g
        mu = B * D + 1e-300
        N = max(H.sum(), 1.0)  # objective normalised per star for conditioning
        nll = np.sum(mu - H * np.log(mu)) / N
        w = (1 - H / mu) / N  # d nll / d mu
        gb = self.Phi.T @ (w * mu)
        common = w * B * (-A * g)
        d_m0 = np.sum(common * z / sig)
        d_s = np.sum(common * z / sig * self.dc)
        d_la = np.sum(w * B * (-g) * A * (1 - A))
        d_ls = np.sum(common * z * z)
        dip = [d_m0] + ([d_s] if self.dim == 2 else []) + [d_la, d_ls]
        return nll, np.concatenate([gb, dip])

    def start(self, H, m0):
        # background start: weighted least squares of log(H + 1) on the basis
        w = np.sqrt(H + 1.0)
        b = np.linalg.lstsq(self.Phi * w[:, None], np.log(H + 1.0) * w, rcond=None)[0]
        return np.concatenate([b, [m0] + ([0.75] if self.dim == 2 else []) + [np.log(0.2 / 0.8), np.log(0.03)]])

    def fit_background(self, H):
        """Stage 1: smooth background only (dip switched off)."""
        t = self.start(H, 10.2); k = self.nb + (2 if self.dim == 2 else 1); t[k] = -40.0
        f = lambda b: self.nll_grad(np.concatenate([b, t[self.nb:]]), H)
        r = minimize(lambda b: f(b)[0], t[:self.nb], jac=lambda b: f(b)[1][:self.nb], method="L-BFGS-B",
                     options={"maxiter": 5000, "ftol": 1e-14, "gtol": 1e-9})
        return r.x, r.fun

    def fit(self, H, start=None):
        """Stage 2: full model, from the background fit and a grid of dip starts
        (m0 every 0.05 mag over the bounds; slope 0.3/0.75/1.2 in 2D; sigma 0.02/0.05).
        With `start` given (bootstrap / MC refits), a single local refit from it."""
        if start is not None:
            starts = [start]
        else:
            b, _ = self.fit_background(H)
            starts = []
            for m0 in np.arange(9.85, 10.651, 0.05):
                for s in ((0.3, 0.75, 1.2) if self.dim == 2 else (None,)):
                    for sg in (0.02, 0.05):
                        starts.append(np.concatenate([b, [m0] + ([s] if s is not None else []) +
                                                      [np.log(0.15 / 0.85), np.log(sg)]]))
        best = None
        for st in starts:
            r = minimize(self.nll_grad, st, args=(H,), jac=True, method="L-BFGS-B",
                         bounds=self.bounds, options={"maxiter": 5000, "maxfun": 20000, "ftol": 1e-13, "gtol": 1e-8})
            if best is None or r.fun < best.fun:
                best = r
        return best.x, best.fun

    def nodip_nll(self, H, t):
        tt = t.copy(); tt[self.nb + (2 if self.dim == 2 else 1)] = -40.0
        f = lambda b: self.nll_grad(np.concatenate([b, tt[self.nb:]]), H)
        r = minimize(lambda b: f(b)[0], t[:self.nb], jac=lambda b: f(b)[1][:self.nb], method="L-BFGS-B")
        return r.fun

    def summary(self, t):
        _, m0, s, la, ls = self.unpack(t)
        out = {"m0": float(m0), "depth_A": float(1 / (1 + np.exp(-la))), "sigma_mag": float(np.exp(ls))}
        if self.dim == 2:
            out["slope"] = float(s)
        return out


M2, M1D = Model(2), Model(1)


def hist(dim, col, mg):
    if dim == 2:
        return np.histogram2d(col, mg, [CE, ME])[0].ravel()
    return np.histogram(mg, ME)[0].astype(float)


def ci(vals):
    v = np.array(vals)
    return {"median": float(np.median(v)), "ci68": np.percentile(v, [16, 84]).tolist(),
            "ci95": np.percentile(v, [2.5, 97.5]).tolist(), "n": len(v)}


def boot(model, H, t, n):
    N = int(H.sum()); p = H / N
    out = [model.summary(model.fit(rng.multinomial(N, p).astype(float), start=t)[0]) for _ in range(n)]
    return {k: ci([o[k] for o in out]) for k in out[0]}


def mc_errors(model, d, t, n):
    eG = 1.0857 / d.phot_g_mean_flux_over_error.values
    eB = 1.0857 / d.phot_bp_mean_flux_over_error.values
    eR = 1.0857 / d.phot_rp_mean_flux_over_error.values
    out = []
    for _ in range(n):
        k = len(d)
        plx = d.parallax.values + rng.normal(0, 1, k) * d.parallax_error.values
        G = d.phot_g_mean_mag.values + rng.normal(0, 1, k) * eG
        col = d.phot_bp_mean_mag.values + rng.normal(0, 1, k) * eB - d.phot_rp_mean_mag.values - rng.normal(0, 1, k) * eR
        mg = G + 5 * np.log10(np.clip(plx, 1e-3, None)) - 10
        out.append(model.summary(model.fit(hist(model.dim, col, mg), start=t)[0]))
    return {k: ci([o[k] for o in out]) for k in out[0]}


def fmt(f, b):
    return " ".join(f"{k}={f[k]:.3f}[{b[k]['ci68'][0]:.3f},{b[k]['ci68'][1]:.3f}]" for k in f)


def run_fit(model, col, mg, nboot, label):
    H = hist(model.dim, col, mg)
    t, nll = model.fit(H)
    res = {"n": int(H.sum()), "fit": model.summary(t), "lr_2dlnL_dip_vs_nodip": float(2 * H.sum() * (model.nodip_nll(H, t) - nll))}
    res["bootstrap"] = boot(model, H, t, nboot)
    print(f"  {label}: n={res['n']} 2dlnL={res['lr_2dlnL_dip_vs_nodip']:.1f} {fmt(res['fit'], res['bootstrap'])}", flush=True)
    return res, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", default="clean")
    ap.add_argument("--nboot", type=int, default=300)
    ap.add_argument("--nmc", type=int, default=100)
    a = ap.parse_args()
    df = SELECTIONS[a.selection](load())
    ridge, _, _ = ridge_fn(df)
    df["offset"] = df.bp_rp - ridge(df.MG)
    out = {"selection": a.selection, "region_2d": {"colour": [C0, C1, DC], "MG": [M0, M1, DM]}}

    reg = df[(df.bp_rp >= C0) & (df.bp_rp < C1) & (df.MG >= M0) & (df.MG < M1)]
    print(f"[{a.selection}] 2D full sample", flush=True)
    full, t = run_fit(M2, reg.bp_rp.values, reg.MG.values, a.nboot, "2D full")
    full["meas_err_mc"] = mc_errors(M2, reg, t, a.nmc)
    print("  meas-err MC:", {k: [round(x, 4) for x in v["ci68"]] for k, v in full["meas_err_mc"].items()}, flush=True)
    out["full_2d"] = full

    # 1D along-sequence fit of all stars on the main sequence (|offset| < 0.35)
    seq = df[(df.MG >= M0) & (df.MG < M1) & (df.offset.abs() < 0.35)]
    out["full_1d"], _ = run_fit(M1D, None, seq.MG.values, a.nboot, "1D all |offset|<0.35")

    # Part 4a: colour-offset quintiles, 1D along the sequence
    qs = np.percentile(seq.offset, np.linspace(0, 100, 6))
    rows = []
    for i in range(5):
        hi_ok = (seq.offset < qs[i + 1]) if i < 4 else (seq.offset <= qs[i + 1])
        sub = seq[(seq.offset >= qs[i]) & hi_ok]
        r, _ = run_fit(M1D, None, sub.MG.values, a.nboot, f"offset Q{i+1} [{qs[i]:+.3f},{qs[i+1]:+.3f}]")
        r.update({"quintile": i + 1, "range": [float(qs[i]), float(qs[i + 1])],
                  "median_offset": float(np.median(sub.offset)), "median_vtan": float(np.median(sub.vtan))})
        rows.append(r)
    out["offset_quintiles_1d"] = rows

    # Part 4b: tangential-velocity terciles, 2D
    qv = np.percentile(reg.vtan, [0, 100 / 3, 200 / 3, 100])
    rows = []
    for i in range(3):
        hi_ok = (reg.vtan < qv[i + 1]) if i < 2 else (reg.vtan <= qv[i + 1])
        sub = reg[(reg.vtan >= qv[i]) & hi_ok]
        r, _ = run_fit(M2, sub.bp_rp.values, sub.MG.values, a.nboot, f"vtan T{i+1} [{qv[i]:.1f},{qv[i+1]:.1f}] km/s")
        r.update({"tercile": i + 1, "range_kms": [float(qv[i]), float(qv[i + 1])],
                  "median_offset": float(np.median(sub.offset))})
        rows.append(r)
    out["vtan_terciles_2d"] = rows
    dump(out, f"results/dipfit_{a.selection}.json")


if __name__ == "__main__":
    main()
