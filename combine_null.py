"""Combine all null realisations for a selection and recompute the global p-value."""
import glob, json, sys
import numpy as np
from scipy.stats import gumbel_r, norm
from common import dump

sel = sys.argv[1] if len(sys.argv) > 1 else "clean"
files = sorted(glob.glob(f"results/Tnull_{sel}*.npy"))
Tn = np.concatenate([np.load(f) for f in files])
res = json.load(open(f"results/significance_{sel}.json"))
T = res["T_obs"]
loc, scale = gumbel_r.fit(Tn)
# Gumbel fitted to the upper half of the null only (tail-focused), as a check
up = Tn[Tn > np.median(Tn)]
res["combined_null"] = {
    "files": files, "nsim": int(len(Tn)), "n_ge_Tobs": int(np.sum(Tn >= T)),
    "p_global_empirical_upper": float((1 + np.sum(Tn >= T)) / (1 + len(Tn))),
    "z_empirical_lower_bound": float(norm.isf((1 + np.sum(Tn >= T)) / (1 + len(Tn)))),
    "T_null_max": float(Tn.max()), "T_null_q": {q: float(np.percentile(Tn, q)) for q in (50, 95, 99, 99.9, 99.99)},
    "gumbel_all": {"loc": loc, "scale": scale, "p": float(gumbel_r.sf(T, loc, scale)),
                   "z": float(norm.isf(gumbel_r.sf(T, loc, scale)))},
}
print(json.dumps(res["combined_null"], indent=1, default=float)[:1500])
dump(res, f"results/significance_{sel}.json")
