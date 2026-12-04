"""Part 1: independent reproduction of Jao et al. 2018 Table 1 on Gaia DR3.

Protocol, from the discovery paper (Sec. II, Fig. 2, Table 1): 0.05-mag colour strips over
2.30 <= BP-RP < 2.70; per strip, a histogram of M_G over 9.0-11.0 with 0.051-mag bins; a
Gaussian model of the star distribution along M_G; the decrement in a bin is
(fitted - observed)/fitted; the gap bin is the bin of largest decrement.

Choices the paper leaves open, and what we do (each varied as a robustness axis):
  * Gaussian fit: Poisson maximum likelihood over all bins (variant: gap window excluded).
  * Bin phase: edges start at 9.0 (variants: shifted by 1/3 and 2/3 bin).
  * Gap-bin search window: bin centres in [9.9, 10.5] (contains the DR2 locus 10.04-10.34
    with margin; the unrestricted 9-11 maximum can land in low-count wings).
Uncertainties: 2000 multinomial bootstrap resamples of the strip's histogram (exactly
equivalent to resampling stars for a binned statistic), refitting the Gaussian each time.
"""
import numpy as np
from scipy.optimize import minimize
from common import load, SELECTIONS, JAO2018, dump

BIN = 0.051
STRIPS = [round(2.30 + 0.05 * i, 2) for i in range(8)]
SEARCH = (9.9, 10.5)
NBOOT = 2000
rng = np.random.default_rng(20261203)


def edges_for(phase):
    lo = 9.0 + phase * BIN
    n = int(np.floor((11.0 - lo) / BIN + 1e-9))
    return lo + BIN * np.arange(n + 1)


def gauss_counts(p, centres):
    a, mu, sig = p
    return a * np.exp(-0.5 * ((centres - mu) / sig) ** 2)


def fit_gauss(counts, centres, mask=None):
    m = np.ones_like(counts, bool) if mask is None else mask
    c, x = counts[m], centres[m]
    p0 = [c.max(), x[np.argmax(c)], 0.5]

    def nll(q):
        a, mu, ls = q
        lam = np.exp(a) * np.exp(-0.5 * ((x - mu) / np.exp(ls)) ** 2) + 1e-12
        return np.sum(lam - c * np.log(lam))
    r = minimize(nll, [np.log(max(p0[0], 1)), p0[1], np.log(p0[2])], method="Nelder-Mead",
                 options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
    a, mu, ls = r.x
    return np.array([np.exp(a), mu, np.exp(ls)])


def decrements(counts, centres, exclude_gap=False, gap_mask=None):
    mask = None
    if exclude_gap and gap_mask is not None:
        mask = ~gap_mask
    p = fit_gauss(counts, centres, mask)
    model = gauss_counts(p, centres)
    return 1 - counts / model, model, p


def analyse_strip(mg, phase=0.0, exclude_gap=False, dr2_mg=None, nboot=NBOOT):
    e = edges_for(phase)
    centres = 0.5 * (e[1:] + e[:-1])
    counts = np.histogram(mg, e)[0].astype(float)
    win = (centres >= SEARCH[0]) & (centres <= SEARCH[1])
    # exclusion window for the 'gap excluded' variant: +-1 bin around the gap bin found first
    dec0, model0, _ = decrements(counts, centres)
    k = np.flatnonzero(win)[np.argmax(dec0[win])]
    gap_mask = np.abs(np.arange(len(centres)) - k) <= 1
    dec, model, p = decrements(counts, centres, exclude_gap, gap_mask)
    k = np.flatnonzero(win)[np.argmax(dec[win])]
    kdr2 = int(np.argmin(np.abs(centres - dr2_mg))) if dr2_mg is not None else None
    out = {"n": int(len(mg)), "n_in_9_11": int(counts.sum()), "gauss": p,
           "gap_bin_centre": centres[k], "obs": counts[k], "fit": model[k],
           "decrement_pct": 100 * dec[k]}
    if kdr2 is not None:
        out.update({"dr2_bin_centre": centres[kdr2], "decrement_at_dr2_bin_pct": 100 * dec[kdr2]})
    if nboot:
        N = int(counts.sum())
        pr = counts / N
        bmax, bfix, bdr2 = [], [], []
        for _ in range(nboot):
            cb = rng.multinomial(N, pr).astype(float)
            d, _, _ = decrements(cb, centres, exclude_gap, gap_mask)
            bmax.append(d[win].max()); bfix.append(d[k])
            if kdr2 is not None:
                bdr2.append(d[kdr2])
        q = lambda a: (100 * np.percentile(a, [16, 84, 2.5, 97.5])).round(2)
        out["ci_max_bin_68_95"] = q(bmax)   # re-selected maximum (includes selection effect)
        out["ci_fixed_bin_68_95"] = q(bfix)  # at the bin chosen on the real data
        if kdr2 is not None:
            out["ci_dr2_bin_68_95"] = q(bdr2)
    return out


def main():
    df = load()
    results = {}
    for sname, sel in SELECTIONS.items():
        d = sel(df)
        res = {"n_total_9_11_all_box_colours": int(((d.MG >= 9) & (d.MG <= 11)).sum())}
        for variant, kw in {"base": {}, "phase1/3": {"phase": 1 / 3}, "phase2/3": {"phase": 2 / 3},
                            "gap_excluded": {"exclude_gap": True}}.items():
            rows = []
            for (c0, dr2_mg, dr2_dec) in JAO2018:
                s = d[(d.bp_rp >= c0) & (d.bp_rp < c0 + 0.05)]
                r = analyse_strip(s.MG.values, dr2_mg=dr2_mg,
                                  nboot=NBOOT if variant == "base" else 300, **kw)
                r.update({"strip": [c0, round(c0 + 0.05, 2)], "dr2_gap_mg": dr2_mg,
                          "dr2_decrement_pct": dr2_dec})
                rows.append(r)
            res[variant] = rows
        results[sname] = res
        print(f"\n== selection: {sname}  (stars 9<=M_G<=11 in box colours: "
              f"{res['n_total_9_11_all_box_colours']})")
        print("strip       n_9-11 gapMG  dec%  CI68(max-bin)  CI68(fixed)  | DR2: MG  dec% | "
              "dec@DR2bin  CI68   | phase1/3 phase2/3 gapExcl")
        for i, r in enumerate(res["base"]):
            print(f"{r['strip'][0]:.2f}-{r['strip'][1]:.2f} {r['n_in_9_11']:6d} {r['gap_bin_centre']:.3f} "
                  f"{r['decrement_pct']:5.1f} [{r['ci_max_bin_68_95'][0]:5.1f},{r['ci_max_bin_68_95'][1]:5.1f}] "
                  f"[{r['ci_fixed_bin_68_95'][0]:5.1f},{r['ci_fixed_bin_68_95'][1]:5.1f}] | "
                  f"{r['dr2_gap_mg']:.2f} {r['dr2_decrement_pct']:4d} | "
                  f"{r['decrement_at_dr2_bin_pct']:6.1f} [{r['ci_dr2_bin_68_95'][0]:5.1f},{r['ci_dr2_bin_68_95'][1]:5.1f}] | "
                  f"{res['phase1/3'][i]['decrement_pct']:6.1f} {res['phase2/3'][i]['decrement_pct']:6.1f} "
                  f"{res['gap_excluded'][i]['decrement_pct']:6.1f}")
    dump(results, "results/table1_repro.json")


if __name__ == "__main__":
    main()
