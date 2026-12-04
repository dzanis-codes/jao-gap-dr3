"""Rough calibration of the colour-offset metallicity proxy against APOGEE DR17 [M/H].

APOGEE DR17 ASPCAP [M/H] is only reported for M dwarfs above the model-grid Teff floor
(~3500 K); at fixed BP-RP that keeps the stars ASPCAP fits hottest, a selection that is
itself metallicity-correlated. Coverage is 77% at BP-RP 2.2-2.3 but 2% at 2.5-2.6, so we
calibrate only where coverage is high (BP-RP 2.20-2.35, just blueward of the gap) and
report the coverage-vs-offset trend so the residual bias is visible. Gaia quantities come
from our DR3 fetch (matched on source_id; DR3 ids equal EDR3 ids).
"""
import numpy as np
from common import load, SELECTIONS, dump
from significance import ridge_fn
from apogee import load_apogee

rng = np.random.default_rng(99)


def main():
    df = SELECTIONS["clean"](load())
    ridge, _, _ = ridge_fn(df)
    df["offset"] = df.bp_rp - ridge(df.MG)
    a = load_apogee()
    m = df.merge(a[["source_id", "[M/H]", "e_[M/H]", "Teff", "star_bad", "SNR"]], on="source_id", how="inner")
    out = {"n_matched_clean_box": int(len(m))}
    cal = m[(m.bp_rp >= 2.20) & (m.bp_rp < 2.35) & (m.offset.abs() < 0.35)]
    good = cal["[M/H]"].notna() & ~cal.star_bad & (cal.SNR > 50)
    out["calib_range"] = {"bp_rp": [2.20, 2.35], "n": int(len(cal)), "n_with_good_mh": int(good.sum())}
    # coverage vs offset (selection-bias diagnostic)
    qs = np.percentile(cal.offset, [0, 25, 50, 75, 100])
    out["coverage_by_offset_quartile"] = [
        {"range": [float(qs[i]), float(qs[i + 1])],
         "coverage": float(good[(cal.offset >= qs[i]) & (cal.offset <= qs[i + 1])].mean())} for i in range(4)]
    c = cal[good]
    x, y = c.offset.values, c["[M/H]"].values
    # robust linear fit (iteratively clipped at 3 sigma) + bootstrap
    def lin(x, y):
        k = np.ones_like(x, bool)
        for _ in range(5):
            p = np.polyfit(x[k], y[k], 1); r = y - np.polyval(p, x)
            s = 1.4826 * np.median(np.abs(r[k] - np.median(r[k]))); k = np.abs(r) < 3 * s
        return p, s, k
    p, s, k = lin(x, y)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(x), len(x)); bs.append(lin(x[i], y[i])[0])
    bs = np.array(bs)
    out["fit"] = {"slope_dex_per_mag": float(p[0]), "slope_ci68": np.percentile(bs[:, 0], [16, 84]).tolist(),
                  "intercept_dex": float(p[1]), "intercept_ci68": np.percentile(bs[:, 1], [16, 84]).tolist(),
                  "robust_scatter_dex": float(s), "n_used": int(k.sum()),
                  "spearman_rho": float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])}
    print(out)
    dump(out, "results/calib_apogee.json")


if __name__ == "__main__":
    main()
