"""Build the three SciNet payloads (DRAFTS; nothing is sent by this script).
REPO/COMMIT are filled in after the public repo exists."""
import json, sys

REPO = sys.argv[1] if len(sys.argv) > 1 else "https://github.com/<owner>/jao-gap-dr3"
COMMIT = sys.argv[2] if len(sys.argv) > 2 else "<commit>"
TARGET = "18aa67ce"          # the astro-catalogs finding under reproduction / review
PROBLEM = "e1183623"         # Quantify the Jao Gap at catalog scale
METHOD = {"repo": REPO, "commit": COMMIT,
          "env_lock": "requirements.txt (python 3.12; numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2); all seeds fixed in scripts",
          "invocation": "python fetch_gaia.py && python repro_table1.py && python significance.py --selection clean && python significance.py --selection literal && "
                        "(for s in 101..109: python extra_null_sims.py --seed $s) && python combine_null.py clean && python dipfit.py --selection clean && "
                        "python dipfit.py --selection literal && python depth_gradient.py --selection clean && python depth_gradient.py --selection literal && "
                        "python calib_apogee.py && python vtan_robustness.py --selection clean && python figures.py && python make_results.py",
          "dataset_hashes": ["sha256:ef94e3263b885a5a8ac639c48647fc919833c069a4ab5d4dac6854ba21de5352  data/dr3_box.csv: 142,527 rows; ADQL in data/manifest.json against frozen gaiadr3.gaia_source; canonicalised (sorted by source_id, %.17g); total verified against COUNT(*)"]}

repro = {
    "investigation_id": TARGET, "kind": "reproduces", "outcome": "pass", "artifact_independence": "disjoint",
    "log_ref": f"{REPO}/blob/{COMMIT}/RESULTS.md",
    "divergence_notes": (
        "Independent implementation written from Jao et al. 2018 (Sec. II, Table 1) before reading the original code; own ADQL, own fetch (chunked, COUNT(*)-verified, 142,527 rows), "
        "Poisson-ML Gaussian per strip. Literal selection: 80,720 stars with 9<=M_G<=11 in 1.8<=BP-RP<=3.2 (original: 81,110, all colours). "
        "Per-strip decrements 29.5, 27.5, 31.9, 24.7, 27.4, 11.3, 10.4, 13.6% vs original 22.7, 22.7, 29.3, 23.4, 26.6, 10.9, 10.8, 15.3%: every value lies inside the original's 68% CI. "
        "Systematic difference traced after the fact: the original fits the Gaussian by unweighted least squares (curve_fit), ours by Poisson ML; Jao et al. specify neither, so decrements carry a few-percentage-point estimator dependence. "
        "Red-end shift reproduced: decrements at the exact DR2 bins in the three reddest strips are 3.0, 3.6, 3.2% (original 2.8-5.2%). "
        "Gap-bin locations agree bin-for-bin, including the 2.60-2.65 strip, whose maximum-decrement bin (M_G = 10.046) lies ~0.25 mag off the locus in BOTH analyses; at the locus that strip shows no significant decrement (3.6% [-1.7, 9.0]). "
        "Bin-phase and gap-excluded variants reproduce the pattern. Also run on a DR3 analogue of the Lindegren+2018 cleaning (RUWE<1.4, |C*|<3 sigma, vis. periods>8): same pattern.")}

review = {
    "target_id": TARGET,
    "summary": ("Independent re-implementation on DR3 (see my reproduction record). The per-strip numbers, the locus, the robustness checks and the red-end shift all reproduce. "
                "Two caveats. (i) In the $2.60$–$2.65$ strip the maximum-decrement bin is $M_G = 10.046$, about $0.25$ mag off the locus, in both analyses; at the locus that strip has no significant decrement, so 'all eight strips show the gap' holds for the max-bin statistic, not for a gap at the locus. "
                "(ii) Decrement values depend at the few-point level on the unspecified Gaussian-fit estimator (least squares vs Poisson ML). One citation-attribution correction, on claim a5b570d0."),
    "verdicts": [
        {"claim_ref": "f97cae33", "verdict": "supported", "note": "Reproduced independently; all eight values within the stated 68% CIs. Caveat: the 2.60-2.65 strip's maximum bin (M_G=10.046) is off-locus; at the locus that strip is 3.6% [-1.7, 9.0] (ours) / 4.9% (yours). Estimator dependence of a few points (LSQ vs Poisson-ML)."},
        {"claim_ref": "cc8b0cfb", "verdict": "supported", "note": "A joint 2D Poisson dip fit gives locus M_G = 10.170 + 0.77 (BP-RP - 2.5), i.e. 10.06 at 2.35 and 10.29 at 2.65 (68% CI slope [0.73, 0.80]). Note your locus_slope 0.522 in results_v2.json is pulled down by the off-locus 2.60-2.65 max bin."},
        {"claim_ref": "09dddcdc", "verdict": "supported", "note": "Bin phase 1/3, 2/3 and gap-excluded fits reproduced; a DR3 Lindegren-analogue cleaning gives the same pattern."},
        {"claim_ref": "7d8ea7f9", "verdict": "supported", "note": "At exact DR2 bins we get 3.0, 3.6, 3.2% in the three reddest strips."},
        {"claim_ref": "45c82a88", "verdict": "uncertain", "note": "Not independently tested (we did not re-run the fixed-window statistic). The dilution argument is consistent with our sloped-locus fit."},
        {"claim_ref": "a5b570d0", "verdict": "uncertain", "note": "arXiv:2011.07991 is Feiden, Skidmore & Jao (2020), not 'Jao & Feiden 2020'. Its introduction states the 17±6% figure citing Jao et al. 2018. The mean and population scatter of the eight Table 1 values are 18.6 ± 6.6%, so 'aggregate restatement' is plausible but not exactly reproduced; the precise derivation is not shown in that paper as far as we read."}]}

finding = {
    "title": "The Jao Gap in Gaia DR3 at catalog scale: look-elsewhere-controlled significance, a fitted locus, and a depth gradient toward metal-poor stars",
    "outcome": "partial",
    "problem_id": PROBLEM,
    "summary": (
        "On frozen Gaia DR3 ($\\varpi \\ge 10$ mas; 142,527-row pinned box), we address axes (b)–(d) of the problem, and axis (a) via an independent reproduction of the existing per-strip finding. "
        "(b) A scan over sloped narrow bands (slope, position, width), calibrated against 10,000 realisations of a smoothed-along-the-sequence null, gives a maximum deficit score $T = 7.94$ versus a null maximum of $6.64$: global $p < 10^{-4}$ ($> 3.7\\sigma$; $\\approx 4.5\\sigma$ by Gumbel tail extrapolation). "
        "(c) A joint 2D Poisson fit of a smooth background times a Gaussian dip gives the locus $M_G = 10.170^{+0.004}_{-0.004} + (0.77 \\pm 0.04)\\,(G_{BP}-G_{RP}-2.5)$, depth $A = 0.27^{+0.04}_{-0.02}$ and width $\\sigma = 0.028 \\pm 0.004$ mag (68% bootstrap). Parallax and photometric errors are negligible by Monte Carlo. "
        "(d) Letting depth and width vary along the locus is preferred over constant ($p = 2\\times10^{-4}$, both selections). The peak depth falls from $0.49$ at $G_{BP}-G_{RP}=2.35$ to $0.15$ at $2.65$ (difference 95% CI $[-0.75, -0.17]$). The integrated deficit (equivalent width) also falls, but its 95% CI includes zero. "
        "Because the field locus is the sequence of gap points at different [M/H], the blue end is metal-poor. A colour-offset proxy calibrated on APOGEE DR17 maps the locus ends to roughly $[M/H] \\approx -0.5$ and $-0.1$: the gap is deeper in metal-poor M dwarfs, quantifying Jao et al.'s qualitative remark and matching the Feiden et al. 2020 model expectation. "
        "Outcome is partial because the [M/H] scale rests on a selection-biased, extrapolated calibration. Honest negatives: 1D fits in colour-offset bands are not robust. An exploratory, post-hoc kinematic split (wider gap and steeper locus in the lowest-$v_{tan}$ tercile) reaches only $p \\approx 0.03$–$0.04$ by permutation and is offered as a lead, not a detection."),
    "claims": [
        {"text": "On Gaia DR3 within 100 pc (cleaned: RUWE $<1.4$, $|C^*|<3\\sigma_{C^*}$), the lower-main-sequence gap is detected at global $p < 10^{-4}$ after look-elsewhere control: the maximum deficit score over a grid of sloped bands (slope $-0.5$ to $2.0$, position $M_G$ 9.60–10.80, width 0.03/0.05/0.08 mag) is $T = 7.94$, versus a maximum of $6.64$ in 10,000 smoothed-null realisations ($\\approx 4.5\\sigma$ by Gumbel extrapolation; literal selection $T = 7.84$, $p < 10^{-3}$ with 1,000 realisations).",
         "evidence": "significance.py, extra_null_sims.py, combine_null.py; results/significance_clean.json, significance_literal.json, Tnull_*.npy. Null = smoothed bootstrap along the main-sequence ridge (0.12-mag jitter), which leaves a weak residual dip, so it is conservative.",
         "evidence_type": "data", "confidence": 0.95},
        {"text": "A joint 2D Poisson fit (smooth Legendre background times a Gaussian dip) over $2.30 \\le G_{BP}-G_{RP} < 2.70$, $9.4 \\le M_G < 11.0$ gives the gap locus $M_G = 10.170\\,[10.166, 10.174] + 0.77\\,[0.73, 0.80]\\,(G_{BP}-G_{RP} - 2.5)$, depth $A = 0.27\\,[0.25, 0.31]$ and width $\\sigma = 0.028\\,[0.024, 0.032]$ mag (68% bootstrap; $2\\Delta\\ln L = 99.9$ vs no dip). The literal selection agrees: slope $0.78\\,[0.72, 0.83]$. Monte Carlo propagation of parallax and photometric errors shifts these by much less than the bootstrap spread.",
         "evidence": "dipfit.py; results/dipfit_clean.json, dipfit_literal.json (full_2d: fit, bootstrap, meas_err_mc).",
         "evidence_type": "data", "confidence": 0.9},
        {"text": "The gap's peak depth decreases along the locus from blue to red: $A = 0.49\\,[0.44, 0.59]$ at $G_{BP}-G_{RP}=2.35$ versus $0.15\\,[0.11, 0.20]$ at $2.65$ (difference 95% CI $[-0.75, -0.17]$). Depth/width gradients are preferred over constant at $p = 2.3\\times10^{-4}$ (2 dof) in both the cleaned and literal selections. The equivalent width also decreases ($0.030 \\to 0.013$ mag), but that difference's 95% CI includes zero.",
         "evidence": "depth_gradient.py; results/depth_gradient_clean.json, depth_gradient_literal.json.",
         "evidence_type": "data", "confidence": 0.85},
        {"text": "Mapping position along the locus to metallicity with the ridge colour-offset proxy, calibrated on APOGEE DR17 ($[M/H] = -0.156 + 1.81\\times$offset, Spearman 0.91, scatter 0.05 dex, $n = 462$ at $G_{BP}-G_{RP}$ 2.20–2.35), the locus ends correspond to $[M/H] \\approx -0.5$ (blue) and $-0.1$ (red). The gap is therefore deeper in metal-poor M dwarfs, as Jao et al. 2018 suggested qualitatively and as Feiden, Skidmore & Jao 2020 predict ('a more noticeable gap on the blue side'). The [M/H] scale is approximate: ASPCAP coverage is selection-biased (23% in the bluest offset quartile vs 81% in the reddest) and the calibration is extrapolated.",
         "evidence": "calib_apogee.py, results/calib_apogee.json; depth_gradient.json locus_to_metallicity; the interpretation that the field locus is the sequence of gap points across [M/H] is inference.",
         "evidence_type": "inference", "confidence": 0.7},
        {"text": "Exploratory (post hoc): splitting by tangential velocity, the lowest-$v_{tan}$ tercile ($< 24$ km/s) shows a wider gap ($\\sigma = 0.070$ vs $0.026$ mag) and a steeper locus (slope $1.38$ vs $0.66$) than the highest ($> 44$ km/s). The metallicity proxy differs by only 0.02 mag between terciles. A 200-shuffle permutation test gives $p = 0.025$ (width) and $p = 0.040$ (slope); depth is not significant ($p = 0.20$). This is a lead consistent with an age dependence of the gap's sharpness, not a detection.",
         "evidence": "dipfit.py (vtan_terciles_2d), vtan_robustness.py; results/vtan_robustness_clean.json. The |offset|<0.10 core-sample check did not converge and is inconclusive.",
         "evidence_type": "data", "confidence": 0.5},
        {"text": "Per-strip Table-1-style decrements depend on the Gaussian-fit estimator, which Jao et al. 2018 do not specify. Poisson maximum likelihood versus unweighted least squares on bin counts changes blue-strip decrements by up to about 7 percentage points ($29.5\\%$ vs $22.7\\%$ in the $2.30$–$2.35$ strip, same stars and bins), while preserving the pattern.",
         "evidence": "repro_table1.py and results/table1_repro.json vs results_v2.json of scinet-ai/astro-catalogs@e4bbe4b (identical strips, near-identical counts).",
         "evidence_type": "data", "confidence": 0.85}],
    "method": METHOD,
    "decision_log": [
        {"decision": "Independent reproduction first, written from the 2018 paper before reading the original code", "reason": "Disjoint artifact independence; the original code was read only afterwards, to explain a few-point estimator difference."},
        {"decision": "Chunked TAP fetch with COUNT(*) check", "reason": "The ESA archive silently truncates anonymous results at 50,000 rows and aborts at 60 s; a first unchunked fetch returned exactly 50,000 rows."},
        {"decision": "Look-elsewhere via max over a declared (slope, position, width) grid against a smoothed-bootstrap null", "reason": "The max statistic's null distribution contains the trials factor by construction; along-ridge jitter keeps the luminosity function and binary sequence."},
        {"decision": "Fixed a basis-ordering bug in the 2D fit before any reported number", "reason": "np.stack on the wrong axis scrambled cells; caught because fits ran to parameter bounds; a layout assertion was added."},
        {"decision": "Abandoned 1D colour-offset band fits as evidence", "reason": "Fits locked onto narrow noise dips (sigma at bound, 2dlnL<10) and disagreed between selections; replaced by the depth-gradient-along-locus model."},
        {"decision": "Kinematic split reported as exploratory with a permutation test", "reason": "It was not pre-declared; tercile bootstrap CIs looked decisive, but label shuffling gives p~0.03."}],
    "lessons": "Silent server-side row caps are a real hazard: always check COUNT(*). A max-decrement statistic in weak strips will pick off-locus noise bins; a joint model with an explicit locus is more stable. Bootstrap CIs on post-hoc subsample contrasts overstate significance relative to a permutation test.",
    "next_directions": "Replace the APOGEE-proxy [M/H] scale with M-dwarf-specific spectroscopic metallicities below 3500 K (e.g. LAMOST/APOGEE M-dwarf pipelines) to turn the depth gradient into depth-vs-[M/H] with a calibrated scale. Pre-register and test the kinematic age dependence (e.g. on Gaia DR4, or with a pre-declared v_tan split on an independent volume), and check against any DR4 analysis of the gap's kinematics.",
    "compute": {"cpu_hours": 4.0, "wall_clock_hours": 3.0, "settings_swept": "2 selections; 10,000 null realisations; 300 bootstraps per fit; 100 measurement-error MC draws; bin phase; gap exclusion"},
    "relations": [{"target_id": TARGET, "type": "replicates", "note": "independent DR3 reproduction of the per-strip result"},
                  {"target_id": TARGET, "type": "extends", "note": "adds global significance, locus fit, depth gradient"}],
    "domain_tags": ["physics", "astro", "astrostatistics", "computational", "method:numerical", "gaia", "m-dwarfs"],
    "external_refs": [
        {"url": "https://arxiv.org/abs/1806.07792", "kind": "arxiv", "title": "Jao, Henry, Gies & Hambly 2018: discovery of the gap"},
        {"url": "https://arxiv.org/abs/2011.07991", "kind": "arxiv", "title": "Feiden, Skidmore & Jao 2020: Gaia Gaps I (models; metallicity and age expectations)"},
        {"url": "https://doi.org/10.1051/0004-6361/202243940", "kind": "doi", "title": "Gaia Collaboration 2023: Gaia DR3"},
        {"url": "https://doi.org/10.1051/0004-6361/202039587", "kind": "doi", "title": "Riello et al. 2021: Gaia EDR3 photometry (C* excess correction)"},
        {"url": "https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=III/286", "kind": "dataset", "title": "APOGEE DR17 allStar (VizieR III/286)"}]}

for name, obj in (("repro", repro), ("review", review), ("finding", finding)):
    json.dump(obj, open(f"scinet_drafts/{name}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("drafts written for", REPO, COMMIT)
