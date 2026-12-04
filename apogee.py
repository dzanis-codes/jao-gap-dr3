"""Load the APOGEE DR17 (VizieR III/286, CfA mirror) stars with parallax >= 10 mas."""
import io
import numpy as np
import pandas as pd

PATH = "data/apogee/apogee_dr17_plx10.tsv"


def load_apogee(path=PATH):
    lines = [l for l in open(path, encoding="utf-8") if not l.startswith("#") and l.strip()]
    hdr = [h.strip() for h in lines[0].rstrip("\n").split("\t")]
    df = pd.read_csv(io.StringIO("".join(lines[3:])), sep="\t", names=hdr, dtype=str)
    df = df.apply(lambda s: s.str.strip())
    for c in ["plx", "Gmag", "BPmag", "RPmag", "Teff", "logg", "[M/H]", "e_[M/H]", "[Fe/H]", "SNR", "AFlag", "SFlag"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["source_id"] = pd.to_numeric(df.GaiaEDR3, errors="coerce").astype("Int64")
    df["star_bad"] = (np.right_shift(df.AFlag.fillna(0).to_numpy(np.int64), 23) & 1).astype(bool)
    # keep the highest-SNR entry per Gaia source (duplicates = multiple fields/telescopes)
    df = df.sort_values("SNR", ascending=False).drop_duplicates("source_id")
    return df
