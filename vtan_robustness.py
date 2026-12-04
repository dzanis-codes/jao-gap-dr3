"""Robustness of the gap-vs-tangential-velocity result (post hoc: this test was added AFTER
the tercile split in dipfit.py showed a trend, and is labelled as such in the write-up).

Checks:
  1. quintiles of v_tan (free slope) - is the trend monotone and not a tercile-edge artefact?
  2. slope FIXED at the full-sample value - do depth and width still differ?
  3. permutation null for the tercile contrast: shuffle v_tan labels among stars, refit
     T1 and T3, and compare the observed (sigma_T1 - sigma_T3) and (slope_T1 - slope_T3)
     with the shuffled distribution (fixes the 'any split differs by chance' question).
  4. exclude the over-luminous young / binary band: |colour offset| < 0.10 only.
"""
import argparse
import numpy as np
import dipfit as D
from common import load, SELECTIONS, dump
from significance import ridge_fn

rng = np.random.default_rng(8080)


def fit_free(sub):
    H = D.hist(2, sub.bp_rp.values, sub.MG.values)
    t, f = D.M2.fit(H)
    return D.M2.summary(t), H, t


def fit_fixed_slope(sub, s):
    """Refit with slope pinned to s (bounds collapsed)."""
    H = D.hist(2, sub.bp_rp.values, sub.MG.values)
    saved = D.M2.bounds[D.M2.nb + 1]
    D.M2.bounds[D.M2.nb + 1] = (s, s)
    try:
        b, _ = D.M2.fit_background(H)
        best = None
        for m0 in np.arange(9.95, 10.451, 0.05):
            for sg in (0.02, 0.05):
                st = np.concatenate([b, [m0, s, np.log(0.15 / 0.85), np.log(sg)]])
                x, f = D.M2.fit(H, start=st)
                if best is None or f < best[1]:
                    best = (x, f)
    finally:
        D.M2.bounds[D.M2.nb + 1] = saved
    return D.M2.summary(best[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", default="clean")
    ap.add_argument("--nperm", type=int, default=200)
    a = ap.parse_args()
    df = SELECTIONS[a.selection](load())
    ridge, _, _ = ridge_fn(df)
    df["offset"] = df.bp_rp - ridge(df.MG)
    reg = df[(df.bp_rp >= D.C0) & (df.bp_rp < D.C1) & (df.MG >= D.M0) & (df.MG < D.M1)].copy()
    out = {"selection": a.selection}
    full, _, _ = fit_free(reg); s_full = full["slope"]
    out["full"] = full

    def split(d, k):
        q = np.percentile(d.vtan, np.linspace(0, 100, k + 1))
        lab = np.clip(np.searchsorted(q, d.vtan.values, side="right") - 1, 0, k - 1)
        return lab, q

    lab5, q5 = split(reg, 5)
    out["quintiles_free"] = []
    for i in range(5):
        s, _, _ = fit_free(reg[lab5 == i])
        s["range_kms"] = [float(q5[i]), float(q5[i + 1])]; out["quintiles_free"].append(s)
        print("Q", i + 1, {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()}, flush=True)

    lab3, q3 = split(reg, 3)
    out["terciles_fixed_slope"] = []
    for i in range(3):
        s = fit_fixed_slope(reg[lab3 == i], s_full); s["range_kms"] = [float(q3[i]), float(q3[i + 1])]
        out["terciles_fixed_slope"].append(s)
        print("T(fixed s)", i + 1, {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()}, flush=True)

    core = reg[reg.offset.abs() < 0.10]
    lab3c, q3c = split(core, 3)
    out["terciles_core_offset_lt_0.10"] = []
    for i in range(3):
        s, _, _ = fit_free(core[lab3c == i]); s["range_kms"] = [float(q3c[i]), float(q3c[i + 1])]
        out["terciles_core_offset_lt_0.10"].append(s)
        print("T(core)", i + 1, {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()}, flush=True)

    # permutation test on the T1 vs T3 contrast
    s1, _, _ = fit_free(reg[lab3 == 0]); s3, _, _ = fit_free(reg[lab3 == 2])
    obs = {"dsigma": s1["sigma_mag"] - s3["sigma_mag"], "dslope": s1["slope"] - s3["slope"],
           "dA": s1["depth_A"] - s3["depth_A"]}
    perm = []
    for _ in range(a.nperm):
        sh = rng.permutation(lab3)
        p1, _, _ = fit_free(reg[sh == 0]); p3, _, _ = fit_free(reg[sh == 2])
        perm.append({"dsigma": p1["sigma_mag"] - p3["sigma_mag"], "dslope": p1["slope"] - p3["slope"],
                     "dA": p1["depth_A"] - p3["depth_A"]})
    out["permutation"] = {"observed": obs, "nperm": a.nperm}
    for k in obs:
        v = np.array([p[k] for p in perm])
        out["permutation"][f"p_two_sided_{k}"] = float((1 + np.sum(np.abs(v) >= abs(obs[k]))) / (1 + len(v)))
        out["permutation"][f"null_sd_{k}"] = float(v.std())
    print(out["permutation"], flush=True)
    dump(out, f"results/vtan_robustness_{a.selection}.json")


if __name__ == "__main__":
    main()
