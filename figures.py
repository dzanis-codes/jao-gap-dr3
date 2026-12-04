"""Figures for the Jao Gap analysis (reads results/*.json, data/dr3_box.csv)."""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load, SELECTIONS
from significance import ridge_fn

plt.rcParams.update({"font.size": 9, "figure.dpi": 150})


def fig_cmd(sel="clean"):
    df = SELECTIONS[sel](load())
    fit = json.load(open(f"results/dipfit_{sel}.json"))["full_2d"]["fit"]
    sig = json.load(open(f"results/significance_{sel}.json"))
    m = (df.bp_rp >= 2.2) & (df.bp_rp < 2.8) & (df.MG >= 9.2) & (df.MG < 11.2)
    d = df[m]
    H, xe, ye = np.histogram2d(d.bp_rp, d.MG, [np.arange(2.2, 2.8001, 0.01), np.arange(9.2, 11.2001, 0.01)])
    # residual vs a smoothed version along M_G (Gaussian 0.08 mag) to make the narrow gap visible
    from scipy.ndimage import gaussian_filter1d
    S = gaussian_filter1d(H, 8, axis=1)
    R = np.where(S > 2, (H - S) / np.sqrt(S), 0)
    fig, ax = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    ax[0].pcolormesh(xe, ye, np.log10(H.T + 1), cmap="Greys")
    ax[0].set_title(f"Gaia DR3, d<100 pc ({sel}); log counts")
    im = ax[1].pcolormesh(xe, ye, gaussian_filter1d(gaussian_filter1d(R, 1.5, 0), 1.5, 1).T, cmap="RdBu", vmin=-1.5, vmax=1.5)
    fig.colorbar(im, ax=ax[1], label="(obs - smooth)/sqrt(smooth); red = deficit")
    ax[1].set_title("residual vs 0.08-mag smoothing along $M_G$")
    c = np.linspace(2.3, 2.7, 10)
    for cc in (2.27, 2.73):  # locus marked by edge ticks only, so the feature stays visible
        ax[1].plot(cc, fit["m0"] + fit["slope"] * (cc - 2.5), ">" if cc < 2.5 else "<", color="k", ms=6)
    for a in ax[:1]:
        a.plot(c, fit["m0"] + fit["slope"] * (c - 2.5), "-", color="C1", lw=0.8, alpha=0.8, label="fitted locus")
        jc = np.array([r[0] + 0.025 for r in __import__("common").JAO2018]); jm = np.array([r[1] for r in __import__("common").JAO2018])
        a.plot(jc, jm, "x", color="C2", ms=4, label="Jao+2018 DR2 gap bins")
        a.set_xlabel("$G_{BP}-G_{RP}$")
    ax[0].set_ylabel("$M_G$"); ax[0].invert_yaxis(); ax[0].legend(loc="lower left", fontsize=7)
    fig.tight_layout(); fig.savefig(f"results/fig_cmd_{sel}.png"); plt.close(fig)


def fig_null(sel="clean"):
    sig = json.load(open(f"results/significance_{sel}.json"))
    Tn = np.concatenate([np.load(f) for f in sorted(glob.glob(f"results/Tnull_{sel}*.npy"))])
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.hist(Tn, 60, color="0.6", label=f"null maxima (n={len(Tn)})")
    ax.axvline(sig["T_obs"], color="C3", label=f"observed T = {sig['T_obs']:.2f}")
    ax.set_xlabel("T = max deficit score over (slope, position, width)"); ax.set_yscale("log"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"results/fig_null_{sel}.png"); plt.close(fig)


def fig_proxies(sel="clean"):
    """Left: depth and width along the locus (depth_gradient.py) with approx. [M/H] axis.
    Right: gap width and depth vs tangential velocity quintiles (vtan_robustness.py)."""
    g = json.load(open(f"results/depth_gradient_{sel}.json"))
    v = json.load(open(f"results/vtan_robustness_{sel}.json"))
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.3))
    cs = np.array([2.35, 2.50, 2.65]); tags = ["blue2.35", "mid2.50", "red2.65"]
    for key, col, lab in (("A", "C0", "depth A"), ("sigma", "C1", "width sigma [mag] x5")):
        y = np.array([g["fit"][f"{key}_{t}"] for t in tags]); k = 5 if key == "sigma" else 1
        lo = np.array([g["bootstrap"][f"{key}_{t}"]["ci68"][0] for t in tags]); hi = np.array([g["bootstrap"][f"{key}_{t}"]["ci68"][1] for t in tags])
        ax[0].errorbar(cs, k * y, yerr=[k * (y - lo), k * (hi - y)], fmt="o-", color=col, capsize=2, label=lab)
    mh = g["locus_to_metallicity"]["approx_MH_dex"]
    for c, m in zip(cs, mh):
        ax[0].annotate(f"[M/H]~{m:+.2f}", (c, 0.02), ha="center", fontsize=7, color="0.4")
    ax[0].set_xlabel("$G_{BP}-G_{RP}$ along the gap locus"); ax[0].set_ylim(0, None)
    ax[0].set_title(f"along the locus (LR test p={g['p_lr_2dof']:.1g})"); ax[0].legend(fontsize=7)
    q = v["quintiles_free"]
    x = [np.mean(r["range_kms"]) if r["range_kms"][1] < 200 else r["range_kms"][0] * 1.3 for r in q]
    ax[1].plot(x, [r["sigma_mag"] * 5 for r in q], "o-", color="C1", label="width sigma x5 (free slope)")
    ax[1].plot(x, [r["depth_A"] for r in q], "o-", color="C0", label="depth A (free slope)")
    ax[1].plot(x, [r["slope"] / 4 for r in q], "s--", color="C2", label="locus slope / 4")
    ax[1].set_xlabel("$v_{tan}$ quintile (km/s; last point placed at 1.3x its lower edge)")
    ax[1].set_title("vs tangential velocity (kinematic age proxy)"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"results/fig_proxies_{sel}.png"); plt.close(fig)


if __name__ == "__main__":
    for f in (fig_cmd, fig_null, fig_proxies):
        try:
            f()
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
