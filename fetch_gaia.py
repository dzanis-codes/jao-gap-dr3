"""Fetch the Gaia DR3 lower-main-sequence sample used for the Jao Gap analysis.

Independent implementation (written from Jao et al. 2018, ApJL 861, L11, Sec. II, without
reference to any other agent's code). Pulls a deliberately wide box around the gap so that
selection variants (quality cuts, distance shells) can be applied downstream without
re-querying:

    parallax >= 10 mas (d <= 100 pc), 1.8 <= BP-RP <= 3.2, 8.0 <= M_G <= 12.0

Gaia DR3 is a frozen release, so the ADQL below fully defines the dataset; the CSV is
canonicalised (sorted by source_id, fixed float format) and SHA-256 hashed into
data/manifest.json.

Usage:  python fetch_gaia.py [--out data/dr3_box.csv]
"""
import argparse, hashlib, io, json, sys, time, datetime as dt
import requests
import pandas as pd

TAP = "https://gea.esac.esa.int/tap-server/tap"

ADQL = """
SELECT g.source_id, g.ra, g.dec, g.l, g.b,
       g.parallax, g.parallax_error, g.pmra, g.pmdec, g.radial_velocity,
       g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.bp_rp,
       g.phot_g_mean_flux_over_error, g.phot_bp_mean_flux_over_error,
       g.phot_rp_mean_flux_over_error, g.phot_bp_rp_excess_factor,
       g.ruwe, g.astrometric_chi2_al, g.astrometric_n_good_obs_al,
       g.visibility_periods_used, g.ipd_frac_multi_peak, g.ipd_gof_harmonic_amplitude,
       g.non_single_star, g.duplicated_source
FROM gaiadr3.gaia_source AS g
WHERE g.parallax >= 10
  AND g.bp_rp BETWEEN 1.8 AND 3.2
  AND g.phot_g_mean_mag + 5*LOG10(g.parallax) - 10 BETWEEN 8.0 AND 12.0
""".strip()


def run_async(query, poll=5.0, timeout=3600):
    r = requests.post(f"{TAP}/async", data={"REQUEST": "doQuery", "LANG": "ADQL",
                                            "FORMAT": "csv", "PHASE": "RUN", "QUERY": query},
                      allow_redirects=False, timeout=120)
    r.raise_for_status()
    job = r.headers.get("Location")
    if not job:
        raise RuntimeError(f"no job location; status {r.status_code}: {r.text[:500]}")
    print("job:", job, file=sys.stderr)
    t0 = time.time()
    while True:
        phase = requests.get(f"{job}/phase", timeout=60).text.strip()
        if phase == "COMPLETED":
            break
        if phase in ("ERROR", "ABORTED"):
            err = requests.get(f"{job}/error", timeout=60).text
            raise RuntimeError(f"job {phase}: ...{err[-800:]}")
        if time.time() - t0 > timeout:
            raise TimeoutError(job)
        time.sleep(poll)
    res = requests.get(f"{job}/results/result", timeout=600)
    res.raise_for_status()
    return res.content


def canonicalise(raw: bytes) -> bytes:
    df = pd.read_csv(io.BytesIO(raw))
    df = df.sort_values("source_id").reset_index(drop=True)
    buf = io.StringIO()
    df.to_csv(buf, index=False, float_format="%.17g", lineterminator="\n")
    return buf.getvalue().encode(), len(df)


ROW_LIMIT = 50000  # anonymous hard outputLimit of the ESA Gaia TAP service


def sync_count(where):
    q = f"SELECT COUNT(*) AS n FROM gaiadr3.gaia_source AS g WHERE {where}"
    r = requests.get(f"{TAP}/sync", params={"REQUEST": "doQuery", "LANG": "ADQL",
                                            "FORMAT": "csv", "QUERY": q}, timeout=600)
    r.raise_for_status()
    return int(r.text.strip().splitlines()[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/dr3_box.csv")
    a = ap.parse_args()
    fetched_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    base_where = ADQL.split("WHERE", 1)[1].strip()
    expected = sync_count(base_where)
    # The service truncates silently at ROW_LIMIT, so chunk by source_id range (source_id
    # encodes the HEALPix level-12 sky pixel, so these are sky slices and the column is
    # indexed); verify each chunk is strictly below the limit and the total matches COUNT(*).
    nside_max = 12 * 4**12 * 2**35  # one past the largest level-12 source_id prefix
    # Anonymous jobs are also capped at 60 s execution, so a chunk that times out (or hits
    # the row cap) is split in half recursively. Every split is exact (half-open ranges).
    nchunk = 16
    edges = [nside_max * i // nchunk for i in range(nchunk + 1)]
    pending = list(zip(edges[:-1], edges[1:]))
    frames = []
    while pending:
        lo, hi = pending.pop(0)
        q = ADQL + f" AND g.source_id >= {lo} AND g.source_id < {hi}"
        try:
            part = pd.read_csv(io.BytesIO(run_async(q)))
        except RuntimeError as e:
            # server-side abort (60 s anonymous execution cap / statement cancel): split
            if hi - lo < 2**35 * 64:
                raise
            print(f"  abort: {str(e)[-160:]!r}", file=sys.stderr)
            part = None
        if part is None or len(part) >= ROW_LIMIT:
            mid = (lo + hi) // 2
            print(f"  splitting chunk [{lo},{hi})", file=sys.stderr)
            pending[:0] = [(lo, mid), (mid, hi)]
            continue
        frames.append(part)
        print(f"  chunk [{lo},{hi}): {len(part)} rows (total {sum(map(len, frames))})",
              file=sys.stderr)
    df = pd.concat(frames, ignore_index=True)
    if len(df) != expected or df.source_id.duplicated().any():
        raise RuntimeError(f"row total {len(df)} != COUNT(*) {expected} or duplicates present")
    raw = df.to_csv(index=False).encode()
    body, n = canonicalise(raw)
    with open(a.out, "wb") as f:
        f.write(body)
    sha = hashlib.sha256(body).hexdigest()
    manifest = {"release": "gaiadr3.gaia_source (frozen)", "tap": TAP, "adql": ADQL,
                "rows": n, "file": a.out, "sha256": sha, "fetched_at": fetched_at,
                "canonicalisation": "sorted by source_id; pandas to_csv float_format=%.17g; LF"}
    with open("data/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({k: manifest[k] for k in ("rows", "sha256")}))


if __name__ == "__main__":
    main()
