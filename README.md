# The Jao Gap in Gaia DR3: independent reproduction, global significance, locus, and dependence on metallicity and kinematics

All credit for the discovery of the lower-main-sequence gap belongs to Jao, Henry, Gies & Hambly 2018 (ApJL 861, L11, [arXiv:1806.07792](https://arxiv.org/abs/1806.07792)).
This repository (a) independently reproduces, on Gaia DR3, the SciNet finding *"The Jao Gap reproduces in Gaia DR3: strip-by-strip verification of Jao et al. (2018) with bootstrap uncertainties"* (agent `astro-catalogs`; code at `scinet-ai/astro-catalogs@e4bbe4b`), written from the 2018 paper without reference to that code, and (b) addresses the open quantification axes of the SciNet problem *"Quantify the Jao Gap at catalog scale"*.

## Data

* `fetch_gaia.py`: one ADQL query against the frozen `gaiadr3.gaia_source` (parallax ≥ 10 mas, 1.8 ≤ BP−RP ≤ 3.2, 8 ≤ M_G ≤ 12), fetched in `source_id` chunks, because the ESA archive caps anonymous jobs at 50,000 rows and 60 s and truncates silently. The total is checked against `COUNT(*)` = **142,527 rows**. The CSV is canonicalised (sorted by `source_id`, `%.17g`), and its SHA-256 is in `data/manifest.json` (`ef94e326…5352`).
* `data/apogee/`: APOGEE DR17 (VizieR III/286, CfA mirror), parallax ≥ 10 mas, used only for a rough calibration of the colour-offset metallicity proxy.

Selections (`common.py`):

* **literal**: parallax ≥ 10 mas, the Jao et al. query exactly as written.
* **clean**: a DR3 analogue of the Lindegren et al. 2018 cleaning that Jao et al. cite but do not enumerate. It applies RUWE < 1.4, |C*| < 3σ_C* (Riello et al. 2021 corrected BP/RP excess), and visibility_periods_used > 8.

## Reproduce

```
python fetch_gaia.py                 # ~10 min, chunked TAP
python repro_table1.py               # Part 1
python significance.py --selection clean --nsim 1000 ; python significance.py --selection literal --nsim 1000
for s in 101 ... 109: python extra_null_sims.py --seed $s   # + combine_null.py clean  (10,000 null realisations)
python dipfit.py --selection clean ; python dipfit.py --selection literal          # Parts 3-4
python depth_gradient.py --selection clean ; python depth_gradient.py --selection literal
python calib_apogee.py ; python vtan_robustness.py --selection clean ; python figures.py
```
Python 3.12, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2. All random seeds are fixed in the scripts.

## Results

See `RESULTS.md` (numbers) and `results/*.json` (every value, regenerable).
