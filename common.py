"""Shared loading and selection for the Jao Gap analysis (independent implementation)."""
import json
import numpy as np
import pandas as pd

DATA = "data/dr3_box.csv"

# Jao et al. 2018 Table 1 (DR2, 0-100 pc): colour strip lower edge -> (M_G of gap bin, decrement %)
# The paper's 5th row is printed "2.50-2.60"; by the 0.05-mag strip construction it is 2.50-2.55.
JAO2018 = [(2.30, 10.04, 19), (2.35, 10.09, 24), (2.40, 10.14, 28), (2.45, 10.19, 23),
           (2.50, 10.24, 22), (2.55, 10.24, 14), (2.60, 10.29, 7), (2.65, 10.34, 12)]


def load(path=DATA):
    df = pd.read_csv(path)
    df["MG"] = df.phot_g_mean_mag + 5 * np.log10(df.parallax) - 10
    df["vtan"] = 4.74047 * np.hypot(df.pmra, df.pmdec) / df.parallax  # km/s
    return df


def sel_literal(df):
    """Jao et al. 2018 query as written: parallax >= 10 mas (already applied in the fetch)."""
    return df[np.isfinite(df.bp_rp) & np.isfinite(df.MG)].copy()


def excess_cstar(df):
    """Riello et al. 2021 (A&A 649, A3) corrected BP/RP flux excess C* and its 1-sigma scatter."""
    c = df.bp_rp.values
    C = df.phot_bp_rp_excess_factor.values
    # Riello+2021 Table 2 polynomial for 0.5 <= BP-RP < 4 (our box is 1.8-3.2)
    f = 1.162004 + 0.011464 * c + 0.049255 * c**2 - 0.005879 * c**3
    cstar = C - f
    sig = 0.0059898 + 8.817481e-12 * df.phot_g_mean_mag.values ** 7.618399
    return cstar, sig


def sel_clean(df):
    """DR3 analogue of the Lindegren et al. 2018 (App. C) cleaning Jao et al. 2018 cite.

    The discovery paper names the cleaning ("three-step cuts discussed in Lindegren+2018")
    without enumerating it. DR3 replaces the DR2 unit-weight-error cut (Lindegren eq. C.1)
    with RUWE < 1.4 and the DR2 excess-factor band (eq. C.2) with Riello+2021's corrected
    excess |C*| < 3 sigma_C*; visibility_periods_used > 8 is the third DR2-era astrometric cut.
    """
    d = sel_literal(df)
    cstar, sig = excess_cstar(d)
    m = (d.ruwe < 1.4) & (np.abs(cstar) < 3 * sig) & (d.visibility_periods_used > 8)
    return d[m].copy()


SELECTIONS = {"literal": sel_literal, "clean": sel_clean}


def dump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)
