"""Part 4c: does the gap's depth / width change ALONG the locus?

In a single-age, single-metallicity population the gap is one point on a 1D main sequence;
the sloped field 'locus' is the set of such points for different [M/H]. Position along the
locus therefore maps to metallicity, and a depth gradient along it is a depth-vs-[M/H]
measurement. Model = dipfit 2D model with
    A(c)     = sigmoid(la0 + la1 (c - 2.5)),   sigma(c) = exp(ls0 + ls1 (c - 2.5)),
reported as depth, width and equivalent width EW = A sigma sqrt(2 pi) [mag] at the blue and
red ends of the locus (BP-RP = 2.35, 2.65), their differences, and the likelihood-ratio test
of (la1, ls1) = 0. The colour-along-locus -> [M/H] conversion uses the APOGEE calibration of
the ridge-offset proxy (calib_apogee.py) and the ridge slope at the locus.
"""
import argparse, json
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2, norm
import dipfit as D
from common import load, SELECTIONS, dump
from significance import ridge_fn

rng = np.random.default_rng(5151)
base = D.M2
NB = base.nb
SIG = lambda x: 1 / (1 + np.exp(-x))


def nll_grad(t, H):
    b = t[:NB]; m0, s, la0, la1, ls0, ls1 = t[NB:]
    dc = base.dc
    la = la0 + la1 * dc; ls = ls0 + ls1 * dc
    A = SIG(la); sig = np.exp(ls)
    B = np.exp(np.clip(base.Phi @ b, -30, 30))
    z = (base.M - (m0 + s * dc)) / sig
    g = np.exp(-0.5 * z * z)
    mu = B * (1 - A * g) + 1e-300
    N = max(H.sum(), 1.0)
    nll = np.sum(mu - H * np.log(mu)) / N
    w = (1 - H / mu) / N
    gb = base.Phi.T @ (w * mu)
    cm = w * B * (-A * g)
    dla = w * B * (-g) * A * (1 - A)
    dls = cm * z * z
    grad = [np.sum(cm * z / sig), np.sum(cm * z / sig * dc), np.sum(dla), np.sum(dla * dc), np.sum(dls), np.sum(dls * dc)]
    return nll, np.concatenate([gb, grad])


BOUNDS = [(None, None)] * NB + [(9.8, 10.7), (-0.5, 2.0), (-9, 9), (-60, 60), (np.log(0.005), np.log(0.15)), (-20, 20)]


def fit(H, start):
    r = minimize(nll_grad, start, args=(H,), jac=True, method="L-BFGS-B", bounds=BOUNDS,
                 options={"maxiter": 8000, "maxfun": 40000, "ftol": 1e-14, "gtol": 1e-9})
    return r.x, r.fun


def summ(t):
    m0, s, la0, la1, ls0, ls1 = t[NB:]
    out = {"m0": m0, "slope": s, "la1": la1, "ls1": ls1}
    for tag, c in (("blue2.35", 2.35), ("mid2.50", 2.50), ("red2.65", 2.65)):
        A = SIG(la0 + la1 * (c - 2.5)); sg = np.exp(ls0 + ls1 * (c - 2.5))
        out[f"A_{tag}"] = A; out[f"sigma_{tag}"] = sg; out[f"EW_{tag}"] = A * sg * np.sqrt(2 * np.pi)
    out["dA_red_minus_blue"] = out["A_red2.65"] - out["A_blue2.35"]
    out["dEW_red_minus_blue"] = out["EW_red2.65"] - out["EW_blue2.35"]
    return {k: float(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", default="clean")
    ap.add_argument("--nboot", type=int, default=300)
    a = ap.parse_args()
    df = SELECTIONS[a.selection](load())
    reg = df[(df.bp_rp >= D.C0) & (df.bp_rp < D.C1) & (df.MG >= D.M0) & (df.MG < D.M1)]
    H = D.hist(2, reg.bp_rp.values, reg.MG.values); N = H.sum()
    t0, f0 = base.fit(H)  # constant depth/width model (dipfit)
    b, m0, s, la, ls = base.unpack(t0)
    best = None
    for la1 in (-4, 0, 4):
        for ls1 in (-2, 0, 2):
            st = np.concatenate([b, [m0, s, la, la1, ls, ls1]])
            x, f = fit(H, st)
            if best is None or f < best[1]:
                best = (x, f)
    t, f = best
    lr = 2 * N * (f0 - f)
    res = {"selection": a.selection, "n": int(N), "fit": summ(t),
           "lr_vs_constant_depth_width": float(lr), "p_lr_2dof": float(chi2.sf(lr, 2)),
           "z_lr_2dof": float(norm.isf(chi2.sf(lr, 2)))}
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["fit"].items()}, "LR", round(lr, 2), "p", res["p_lr_2dof"], flush=True)
    bs = []
    p = H / N
    for _ in range(a.nboot):
        Hb = rng.multinomial(int(N), p).astype(float)
        bs.append(summ(fit(Hb, t)[0]))
    res["bootstrap"] = {k: {"median": float(np.median([x[k] for x in bs])),
                            "ci68": np.percentile([x[k] for x in bs], [16, 84]).tolist(),
                            "ci95": np.percentile([x[k] for x in bs], [2.5, 97.5]).tolist()} for k in bs[0]}
    for k in ("dA_red_minus_blue", "dEW_red_minus_blue", "A_blue2.35", "A_red2.65", "EW_blue2.35", "EW_red2.65"):
        print(k, round(res["fit"][k], 4), [round(x, 4) for x in res["bootstrap"][k]["ci68"]], [round(x, 4) for x in res["bootstrap"][k]["ci95"]])
    # colour-along-locus -> [M/H]: offset o = c - ridge(M) along M = m0 + s(c - 2.5)
    ridge, _, _ = ridge_fn(df)
    cal = json.load(open("results/calib_apogee.json"))["fit"]
    cs = np.array([2.35, 2.50, 2.65]); Ms = res["fit"]["m0"] + res["fit"]["slope"] * (cs - 2.5)
    offs = cs - ridge(Ms)
    res["locus_to_metallicity"] = {"bp_rp": cs.tolist(), "MG": Ms.tolist(), "ridge_offset": offs.tolist(),
                                   "approx_MH_dex": (cal["intercept_dex"] + cal["slope_dex_per_mag"] * offs).tolist(),
                                   "note": "APOGEE calibration measured at BP-RP 2.20-2.35 and extrapolated; selection-biased coverage (see calib_apogee.json)"}
    print(res["locus_to_metallicity"])
    dump(res, f"results/depth_gradient_{a.selection}.json")


if __name__ == "__main__":
    main()
