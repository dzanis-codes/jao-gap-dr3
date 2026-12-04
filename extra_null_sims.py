"""Extra null realisations for significance.py (same null, different seeds); combine with
combine_null.py. Usage: python extra_null_sims.py --seed N --nsim 1000 --selection clean"""
import argparse
import numpy as np
from common import load, SELECTIONS
from significance import ridge_fn, null_sim

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--nsim", type=int, default=1000)
ap.add_argument("--selection", default="clean")
a = ap.parse_args()
df = SELECTIONS[a.selection](load())
ridge, _, _ = ridge_fn(df)
Tn = null_sim(df, ridge, np.random.default_rng(a.seed), a.nsim)
np.save(f"results/Tnull_{a.selection}_seed{a.seed}.npy", Tn)
print(a.seed, len(Tn), Tn.max())
