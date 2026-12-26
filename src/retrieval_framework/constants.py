"""Fixed numbers of the retrieval: each has a unit and a reason.

A number that belongs to a case is a ``Config`` field stated in the run specification (``config_schema``). A number
here is fixed on purpose and the specification cannot change it. Each run's target manifest stores ``fixed_values()``
of this module and of the engine (``provenance.target_manifest``). The module imports nothing, so every other module
can read it before the engine is imported. The methods behind the numbers are in docs/method.md.
"""

from __future__ import annotations

__all__ = [
    "ANCHOR_SHORTLIST_FACTOR",
    "ANCHOR_SHORTLIST_MARGIN",
    "ANGSTROM_PER_CM",
    "BASELINE_METALLICITY_RTOL",
    "COLD_BOTTOM_T_K",
    "COND_BINS",
    "COND_PARAMS",
    "DISCARD_EXPLORATION",
    "ENLARGE_PER_DIM",
    "F_LIVE",
    "GUILLOT_F",
    "JOB_HEADROOM_S",
    "KZZ_FLOOR_MULTIPLES",
    "LODDERS2020_LOG_EPS",
    "LSF_R_SAFETY",
    "MIN_REAL_BINS",
    "NOT_A_TABLE_ABSORBER",
    "NUISANCE_NODES",
    "N_LIVE_PER_UPDATE",
    "N_NETWORKS",
    "PHOTOSPHERE_BAR",
    "PPM",
    "PRIOR_Z_EPS",
    "REJECT_BELOW",
    "REJECT_LOGL",
    "SLOW_CHUNK_FACTOR",
    "SPOT_CHECK_END_MARGIN_S",
    "SPOT_CHECK_LOST_WARN_FRAC",
    "SPOT_CHECK_MIN_ESS_FRAC",
    "SPOT_CHECK_POSTERIOR_ROWS",
    "SPOT_CHECK_REJECTED_ROWS",
    "SPOT_CHECK_SECOND_ATOL",
    "SPOT_CHECK_SECOND_CAP_FACTOR",
    "SPOT_CHECK_SHIFT_PARAMS",
    "SPOT_CHECK_SHIFT_SIGMA",
    "STARTUP_MIN_DRAWS",
    "STELLAR_ATLAS_100K_TOP_K",
    "STELLAR_GRID_LOGG",
    "STELLAR_GRID_R",
    "STELLAR_GRID_TEFF_K",
    "STELLAR_GRID_WL_UM",
    "STELLAR_PRIOR_REACH_SIGMA",
    "SYNTH_BAND_PAD_FRAC",
    "SYNTH_R",
    "SYNTH_SIGMA_PPM",
    "TERM_DT_MIN_FROZEN",
    "TP_DRAW_CAP_FACTOR",
    "TP_DRAW_CAP_MIN",
    "TP_DRAW_MIN",
    "T_CHEM_MAX_K",
    "T_EDGE_INSET_K",
    "UNDERFLOW_DENOM",
    "UNMODELED_VMR",
    "WARM_NONE_WARN_FRAC",
    "WARM_START_TRIES",
    "fixed_values",
]

# ---- 1. Physical constants and unit factors ----

# One part per million of the transit depth (offsets, sigmas).
PPM = 1.0e-6
ANGSTROM_PER_CM = 1.0e8
# Lodders (2020) present-day photospheric log eps (the vulcan3 .dat header cites its Table 8); the total-metals factor
# weighs C and S by their knobs.
LODDERS2020_LOG_EPS = {"C": 8.47, "N": 7.85, "O": 8.73, "S": 7.15}

# ---- 2. Fixed model choices: not settable, each with its reason ----

# Exploration ends when the live set holds this share of the evidence.
F_LIVE = 0.03
# Enlargement of each bounding ellipsoid, per dimension: 1.3 cut the posterior mean error from 0.10-0.14 sd to
# 0.02-0.08 sd against nautilus's 1.1 (notes "Sampler").
ENLARGE_PER_DIM = 1.3
# nautilus's default: four ReLU networks, hidden layers 100-50-20.
N_NETWORKS = 4
# The exploration phase's points are dropped from the posterior: keeping them biased logZ by -0.206 (notes "Do not
# retry").
DISCARD_EXPLORATION = True
# Live points per bound update: nautilus's n_update is n_live // N_LIVE_PER_UPDATE (notes "Sampler").
N_LIVE_PER_UPDATE = 2
# In-window cold draws a log10 Kzz decade needs before none certifying refuses the run: 0 of 30 bounds that decade's
# certified fraction below 10 % at 95 % (notes "Design records", launch guards).
STARTUP_MIN_DRAWS = 30
# A rejected draw's log-likelihood is this finite sentinel on device; run_nautilus maps it to -inf. Anything at or below
# REJECT_BELOW is a rejection.
REJECT_LOGL = -1.0e30
REJECT_BELOW = -1.0e29
# vulcan3.state.TERM_DT_MIN_FROZEN, held here because the pipeline imports no engine: vulcan3's first import must
# follow the network selection. tests/test_run_nautilus_main.py compares the two.
TERM_DT_MIN_FROZEN = 4
# Anchors tried, nearest first, for a warm start that is physical: of the starts the nearest anchor cannot give, 97-98 %
# come from one of the 4 nearest (notes "Warm starts").
WARM_START_TRIES = 8
# The nearest-anchor search shortlists with a k-d tree, then ranks by exact squared distances. A shortlist is kept once
# its farthest tree distance squared exceeds the k-th exact one by this relative margin, far above the tree's float64
# rounding (~1e-15), so no anchor left out can reach the k-th place; else it doubles. The first holds FACTOR x k.
ANCHOR_SHORTLIST_MARGIN = 1.0e-9
ANCHOR_SHORTLIST_FACTOR = 4
# A warm run warns when more than this share of its in-window warm rows had no physical start among the anchors tried:
# 7 of 17,424 warm rows (0.04 %) in the GPU test of the start choice (notes "Warm starts").
WARM_NONE_WARN_FRAC = 0.005
# The end-of-run spot-check of a warm run: rows rejected at the step cap, and posterior rows drawn by weight to fill
# the rest of one batch, solved cold (1484 posterior rows on a GH200 run's 1584). Its cost is estimated as the run's
# first cold batch; posterior rows cost more per row than prior draws, and SPOT_CHECK_END_MARGIN_S covers that (notes
# "Warm starts"). The posterior rows are never fewer than this: at 200 rows one two-state row moved the
# worst shift by 0.5 sigma, and its bootstrap error was 0.22 sigma against the 0.1 limit (notes "Runs", wasp39b_all).
SPOT_CHECK_POSTERIOR_ROWS = 200
SPOT_CHECK_REJECTED_ROWS = 100
# The spot-check warns when reweighting by the cold likelihood moves the mean of one of these chemistry parameters by
# more than this many posterior sigma. On the WASP-39b posterior and its measured cold-warm differences the limit
# gives 1.4 % false alarms and finds 93 % of a 0.2 sigma tilt; the largest percentile shift over every parameter, the
# statistic judged before, gave 78 % false alarms at 0.1 (notes "Warm starts").
SPOT_CHECK_SHIFT_PARAMS = ("lnZ", "c_o", "lnKzz", "s_o")
SPOT_CHECK_SHIFT_SIGMA = 0.125
# The spot-check warns when the reweighting effectively keeps less than this share of the rows certified cold: a few
# rows then carry the comparison, and a mean can stay put while a percentile moves by half a sigma. The share was 0.31
# at the 1 % point of bias-free trials on the WASP-39b posterior, the hardest case measured (notes "Warm starts").
SPOT_CHECK_MIN_ESS_FRAC = 0.1
# The spot-check warns when more than this estimated share of its posterior rows does not certify cold, since its shift
# is then measured on few rows: the first campaign's cold re-solve at cap 5000 lost 4.3-8.6 % of the posterior rows
# (notes "Warm starts", "What the 0.1 sigma gate measured"), and 15 % is about 3 sigma of the 200-draw binomial noise
# above the worst (200 draws are the fewest the check makes).
SPOT_CHECK_LOST_WARN_FRAC = 0.15
# The spot-check's posterior rows that do not certify cold at the run's step cap are solved cold again at this many
# times the cap, and only a row that fails again counts against SPOT_CHECK_LOST_WARN_FRAC (the maintainer decided).
# At the survey's cap of 10000 this is 30000, the cap at which 17 of 19 rows certified that the first campaign's cold
# re-solve at cap 5000 lost on WASP-39b and HD 209458b, and 191 of WASP-107b's 200 spot-check rows (notes "Warm
# starts"). Its cost is estimated, not measured, as this many times the run's first cold batch per batch of rows: a
# batch lasts as long as its slowest row, and these rows ran to the cap.
SPOT_CHECK_SECOND_CAP_FACTOR = 3
# cm^-3. The density below which a gas sets neither the step nor the certificate in that second solve (vulcan3's
# ``atol``, 0.1 in the survey's configs). At low Kzz trace gases near the photochemical front hold a fresh start at tiny
# steps, so it reaches the step cap far from steady state. At this floor 156 of 158 such rows of three planets certify,
# on the run's own column (notes "Warm starts"). It is 2e-8 of the gas at 1e-7 bar and 1500 K, and less below.
SPOT_CHECK_SECOND_ATOL = 1.0e4
# s. A PBS job's wall ends this long after the run's governor (tools/submit.py), for the posterior, the summary and
# the spot-check, which runs only if its estimated end is SPOT_CHECK_END_MARGIN_S before that wall. On the survey's runs
# the estimate is at most 9409 s, the check took at most 7774 s, and nautilus, which stops only between batches, ended
# at most about 760 s past the governor (the maintainer decided on 4 h; notes "Warm starts").
JOB_HEADROOM_S = 14400
SPOT_CHECK_END_MARGIN_S = 1800
# Trapezoid nodes in log10 b for an integrated noise inflation. On the WASP-39b case's bins the error against brute
# force falls as h^2: 3.6e-3 nats at 513 nodes in the worst case tried (b piled at its floor), <= 5e-5 on realistic
# spectra (notes "Design records", the integrated nuisances).
NUISANCE_NODES = 2049
# Guillot f: 1/4 is the whole-planet average of the irradiation.
GUILLOT_F = 0.25
# K. The T-P profile is not clipped, since a clip invents an isothermal wall; the pipeline rejects a profile with a
# layer of the ART grid outside the engine's valid RT window inset by this (pipeline.tp_valid).
T_EDGE_INSET_K = 20.0
# K. The chemistry grid reads no opacity table, so it reaches below the RT bottom with its own ceiling: the top of the
# NASA-9 fits' upper segment (1000-6000 K, McBride et al. 2002, NASA/TP-2002-211556), from which the reverse rates
# come. A deep layer above the opacity window stays in equilibrium (notes "Design records", the chemistry bottom).
T_CHEM_MAX_K = 6000.0
# A data source needs at least this many observed bins inside the model band.
MIN_REAL_BINS = 4
# The synthetic bin grid a specification with no data source runs on: resolving power, per-bin sigma (ppm), and the
# fractional inset from the model band edges.
SYNTH_R = 200
SYNTH_SIGMA_PPM = 120.0
SYNTH_BAND_PAD_FRAC = 0.001
# A cell average is a faithful binning operator only when a data bin spans at least this many R1000 model bands. Two
# admits Welbanks et al. (2024)'s native 0.015 um NIRCam bins (R up to 336, about three bands).
LSF_R_SAFETY = 2.0
# Kzz weights near the prior floor are taken at these multiples of the specification's prior_lnKzz lower edge.
KZZ_FLOOR_MULTIPLES = (1.5, 2.0)
# K: a column colder than this at the chemistry bottom carries that bottom's error against a deeper one (tens of ppm
# and more; notes "Design records", the chemistry bottom), so the report gives the posterior weight below it.
COLD_BOTTOM_T_K = 1450.0
# A specification's baseline_metallicity_solar may differ from its case file's O_H over the Lodders O by this relative
# amount: the case files round <X>_H to three significant figures (at most 0.5 %), and a wrong case is off by factors.
BASELINE_METALLICITY_RTOL = 0.01
# The conditioning map: equal bins over each prior box, for these parameters when the case infers them.
COND_BINS = 10
COND_PARAMS = ("lnKzz", "T1bar", "Tirr", "Tint", "lnZ", "c_o")
# A network species the run gives no opacity, abundant in the observable layers, is reported with its abundance, at the
# thresholds of jwst-transit-authority's certify.unmodeled_absorbers. Mean VMR over the transmission photosphere
# PHOTOSPHERE_BAR (bar) above UNMODELED_VMR, an order of magnitude below the bulk carriers. NOT_A_TABLE_ABSORBER are
# absent on purpose: atoms (no IR bands), the CIA and Rayleigh gases H2 and He, and the dipole-free homonuclear N2, O2
# and S2.
UNMODELED_VMR = 1.0e-4
PHOTOSPHERE_BAR = (1.0e-5, 1.0e-2)
NOT_A_TABLE_ABSORBER = (
    *("H", "O", "C", "N", "S", "O_1", "N_2D", "H2", "He", "N2", "O2", "S2"),
    *("Li", "F", "Na", "Mg", "Si", "P", "Cl", "K", "Ti", "V", "Cr", "Fe", "Rb", "atCs"),
)

# ---- 3. Numerical tolerances ----

# A chunk this many times slower per solver iteration than the run's best chunk of its mode is reported in the log.
# On a CPU another job on the run's cores does this: 8x measured, against up to 2.5x between chunks of one run on a
# loaded machine (notes "HPC (NAS GH200) and daw").
SLOW_CHUNK_FACTOR = 5.0
# Floor for a denominator or log argument that may be exactly zero.
UNDERFLOW_DENOM = 1e-300
# The stellar grid of the heterogeneity term and of an eclipse (stellar.py): 100 K steps over the survey's photosphere
# and heterogeneity priors (hosts 4300-6500 K, heterogeneities 0.5-1.2 times that), log g 3.5-5.0 cgs in steps of 0.5
# (every host's gravity inside), 0.6-14 um (the RT bands with margin), at resolving power 3000, three times the RT's
# band grid.
STELLAR_GRID_TEFF_K = (2300, 8000)
STELLAR_GRID_LOGG = (3.5, 5.0)
STELLAR_GRID_WL_UM = (0.6, 14.0)
STELLAR_GRID_R = 3000.0
STELLAR_ATLAS_100K_TOP_K = 7000  # K: above it the atlas files are 200 K apart, and the odd hundreds are interpolated
# The photosphere's Gaussian prior reaches about 5 sigma at sample_prior_u's z = 1e-6; the grid must hold 6 sigma, and a
# draw beyond it is rejected as non-finite (stellar.tls_factor).
STELLAR_PRIOR_REACH_SIGMA = 6.0
# sample_prior_u draws z = sigmoid(u) inside [eps, 1 - eps], so u stays finite.
PRIOR_Z_EPS = 1e-6
# T-P window rejection sampling: the floor on candidates per round, and the cap (max(factor * n, min)) where it raises.
TP_DRAW_MIN = 16
TP_DRAW_CAP_FACTOR = 64
TP_DRAW_CAP_MIN = 4096


def fixed_values() -> dict[str, object]:
    """Return every constant of this module by name, for a run's record.

    Returns
    -------
    dict
        Name to value, tuples as lists, in ``__all__`` order.
    """
    out: dict[str, object] = {}
    for name in __all__:
        value = globals()[name]
        if callable(value):
            continue
        out[name] = list(value) if isinstance(value, tuple) else value
    return out
