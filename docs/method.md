# Method

What the retrieval does, with the source of each method. Results and the reasons behind the rules are in `notes.md`.

## Modules

| Module | Job |
|---|---|
| `constants` | The fixed numbers, each with its unit and reason; imports nothing |
| `config_schema` | `Config` and `validate_config`, the parameter list (`active_parameters`, the one place a mode decides what is sampled; `specs_from_config`), the run banner; no jax |
| `run_setup` | The run specification (`load_spec`, `export_runtime`), logging, a run's identity files |
| `observations` | The observed spectrum and the exact binning and offset operators |
| `tp_profile` | The Guillot T-P evaluator |
| `stellar` | The unocculted stellar heterogeneity factor and its stellar grid |
| `retrieval_forward` | `RetrievalForward`: theta to the native transit depth, on the engine in `vulcan-forward`; the lane route |
| `pipeline` | `Pipeline`: the u-space posterior, the batched likelihood evaluators, the T-P window |
| `nuisance` | The integrated offsets and inflations |
| `fit_quality` | The fit's chi-square at the quoted errors, from the logged group statistics |
| `provenance` | Code and data identity, the target manifest and digest |
| `run_nautilus` | The sampler driver: the likelihood's chunks, the nautilus settings, the resume refusal |
| `chunks` | One padded chunk through a batched evaluator: the active mask, the rejection classes, a cold solve of extra rows, at the run's step cap or another |
| `anchors` | The warm-start anchors: every certified column, keyed by its unit-cube coordinates, and the choice of start |
| `case_keys` | Which Config keys a specification states: required, or refused when its mode does not read them |
| `batch_profiler` | The environment-gated CUDA profiling hook of the likelihood batches |
| `nautilus_report` | Certificate of a finished run, and the command that writes it and the figures |
| `conditioning` | The certificate's conditioning map: where the rejected draws sit in the prior box |
| `warm_checks` | A warm run's guard on its tally, its end-of-run spot-check, and the report's caveat from them |
| `report_figures` | The three figures |
| `validate_env` | Environment validation, run first by every job |
| `hardware` | The device a process runs on, for a run's record, and the solver an analysis tool picks |
| `forward/config` | This repository's paths; importing it hands the engine its data root |

## Parameters

$$\theta = [\ln Z,\ \Delta\ln({\rm C/O}),\ \ln K_{zz},\ [s_o],\ [\ln M],\ \text{T-P},\ \ln R_0,\ \text{cloud},\ [\text{star}],\ \text{offsets},\ \text{noise}]$$

$s_o$ is ln of the S/O multiple of the baseline, and brackets mark optional entries. The star block (with
`stellar_contamination`) is $f_{\rm het}$ for each visit, $T_{\rm het}$ and $\Delta T_{\rm phot}$.
$e^{\ln K_{zz}}$ scales the vulcan3 config's own Kzz profile.
The chemistry and T-P entries re-converge VULCAN (Tsai et al. 2021) and are the expensive part of every likelihood call.
The first entries up to the T-P block are the engine's chemistry vector as it stands (`config_schema.chem_extras` gives
its optional entries, `s_o` then `lnM`, in the engine's `CHEM_EXTRAS` order). $\ln M$ enters the RT too (below);
$\ln R_0$ and the cloud parameters (two for `powerlaw` and for `mie`, four for
`powerlaw_mie`, one for `deck`, none for `none`) enter only the RT, and the instrument offsets apply after the spectrum. The `mie` cloud is the
engine's aerosol term (vulcan-forward `docs/method.md`, "Aerosol"): the Mie extinction of one condensate
(`mie_species`), uniformly mixed, with a log-normal size distribution of stated width (`mie_ln_sigma`, at most the engine's
`AEROSOL_LN_SIGMA_MAX`). Its two
parameters are the log10 mass mixing ratio and the log10 median radius in um; the radius prior stays inside the
condensate table. `powerlaw_mie` adds the two extinctions: the power law's two parameters, then the condensate's;
at the bottom of the amount prior it is the power-law cloud alone. Planet identity enters through what the spec
sets: the observed spectrum, the VULCAN baseline config, gravity and radii, and the priors.

Each prior is uniform on its edges unless noted. `c_o_prior_shape` sets the C/O prior: `log` is uniform in
$\Delta\ln({\rm C/O})$, `linear` is uniform in C/O itself on the same edges (prior type `exp_uniform`: $e^\theta$ is
uniform, so $\theta = \ell + \ln(1 + (e^{h-\ell} - 1) z)$ for a uniform $z$, with density $e^\theta / (e^h - e^\ell)$).

With `infer_lnM` the planet mass is free: $\ln M = \ln(M / M_0)$, $M_0$ the case's mass ($g r_p^2 / G$ from
`tp_gravity_cgs` and `rp_cm`). The chemistry scales its gravity at the vulcan3 config's radius by $e^{\ln M}$
(vulcan-forward `docs/method.md`, "Parameter vector") and the RT scales GM by the same factor
(`transmission_depth_r(..., lnM=)`), from the same theta entry (`Pipeline.rt_args`). Both scale GM, but their radius
anchors differ: the chemistry holds the config's radius near 1 bar and does not follow $\ln R_0$, while the RT holds
$R_{\rm ref} e^{\ln R_0}$ at `p_ref_bar`, so equal $\ln M$ gives equal GM, not equal $g(P)$. The T-P profile keeps the
published mass (below). The prior (type `exp_gaussian`) is a normal law in the mass itself, cut at zero:
$e^\theta = M/M_0 \sim \mathcal{N}(1, \sigma)$ on $M > 0$, with $\sigma$ = `prior_lnM_sigma`, the mass's fractional
error. With $a = \Phi(-1/\sigma)$, the normal's mass below zero, the map from a uniform $z$ is
$\theta = \ln(1 + \sigma\,\Phi^{-1}(a + (1 - a) z))$, and the density per unit theta is
$e^\theta\,\varphi((e^\theta - 1)/\sigma) / (\sigma (1 - a))$, $\varphi$ the standard normal density
(`pipeline.make_uspace`, `run_nautilus._log_box_prior`). $\Delta T_{\rm phot}$ keeps the plain Gaussian.

With `infer_cloud_fraction` the limb is patchy: the depth is $\phi D_{\rm cloud} + (1 - \phi) D_{\rm clear}$ (Line &
Parmentier 2016), where $D_{\rm clear}$ drops the cloud terms and keeps Rayleigh. $\phi$ (`cloud_fraction`)
sits after the cloud's own entries, last in the cloud block, and the RT runs twice per draw.

## T-P profile

exojax's `atmprof_Guillot` (Kawahara et al. 2022) is the irradiated analytic profile of Guillot (2010), with plain
`jnp.exp` rather than the $E_2$ exponential integral, so it is forward-mode clean. The same curve is evaluated on the VULCAN
grid and the ART grid. The chemistry side rebuilds the rates and the T- and composition-dependent structure from it; the
photolysis cross sections are T-independent. The exojax side builds its own hydrostatic transit geometry from the same
T(P) and the chemistry's mean molecular weight, interpolated with `interp_map`.

The profile is never clipped. A draw is rejected if a layer of the RT grid leaves [220, 2980] K (the engine's 200-3000 K
opacity window inset by `T_EDGE_INSET_K`), or a layer of the chemistry grid leaves [220, `T_CHEM_MAX_K`] K. The
chemistry reads no opacity table; its ceiling, 6000 K, is the top of the NASA-9 fits' upper segment, from which the
reverse rates come, and a layer that hot sits deep in thermochemical equilibrium.

$f = 1/4$ is the global-average irradiation convention, an analytic-shape choice and not a terminator measurement, so the
retrieved $(T_{\rm irr}, \kappa, \gamma)$ are flexible shape parameters of the limb profile. The deep parameter, a fixed
$T_{\rm int}$, a retrieved $T_{\rm int}$, or with `tp_deep_param="T1bar"` the temperature at `tp_deep_p_bar`, adds
$\frac{3}{4} T_{\rm int}^4 \tau$ and so sets the deep column. With constant $\kappa$ the deep gradient is 0.25, below the
adiabat, so the profile never turns convective on its own, and $T_{\rm int}$ is a deep-temperature knob, not the planet's
measured intrinsic flux. The optical depth uses `tp_gravity_cgs`, the case's gravity, so the profile does not
follow a sampled $\ln M$: a stated limitation, of a size not measured. Retrieving T at a deep level puts the prior on the quantity the validity window acts on at that level (the window
also acts on every level below it, where the profile is hotter, and a deep T below the irradiation-only value has
no solution: the survey samples $T_{\rm int}$ for that reason):
$T_{\rm int}$ follows in closed form, since $T^4$ is linear in $T_{\rm int}^4$, and a draw whose $T_{\rm int}^4$ would be
negative evaluates to NaN and is rejected.

## Observations

Product CSVs follow the Carter & May (2024) convention. A spec that names a data source is fitted on its bins, or
refused if fewer than `MIN_REAL_BINS` lie in the window and the model band, in a synthetic run too; a synthetic run that
names no source runs on the constant-R synthetic grid (`SYNTH_R`, `SYNTH_SIGMA_PPM`), with the noise scaled by
`truth_noise_inflation`. The binning operator is an exact matrix, so a binned depth's JVP is
$B$ times the native depth's. It applies no instrument line-spread function, so a bin must span at least two model bands of
the R1000 tables; that admits the native 0.015 um NIRCam bins of Welbanks et al. (2024).

## Likelihood

Gaussian, with an optional noise inflation: one factor per group that multiplies the errors (Line et al. 2015 add a variance instead). `make_nuisance_marginal` integrates the offsets
and the inflation(s) out at the same priors: the offset integral is closed form, the inflation a trapezoid in $\log_{10} b$.
Every group but `offset_reference` has an offset; the spec names the reference.

The bins of a group may share noise, as in Holmberg & Madhusudhan (2023, section 6.3). With `obs_correlation` naming the
correlation matrix $\rho$ of the errors, the covariance is $C_{ij} = b^2 \sigma_i \sigma_j \rho_{ij}$: $\rho$ moves no
bin's own error, and an inflation leaves $\rho$ as it is. $\rho$ is zero between groups, since the likelihood multiplies
them. The group statistics are then $R_g = \mathbf{1}^T C_g^{-1} r$, $S_g = r^T C_g^{-1} r$ and
$W_g = \mathbf{1}^T C_g^{-1} \mathbf{1}$ at $b = 1$, and the integrals above are unchanged. `obs_correlation: null` is
independent bins, $\rho$ the identity. How the survey measures $\rho$ is in the survey's methods; this package only reads it.

## Eclipse depths

With `eclipse: true` the data are secondary-eclipse depths, and the model is the dayside's thermal emission:

$$D_\nu = \frac{F_{p,\nu}}{F_{\star,\nu}} \left(\frac{R_{\rm em}}{R_\star}\right)^2,$$

with $F_{p,\nu}$ the engine's `eclipse_flux_tau` (pure absorption, each wavelength at its own photospheric radius relative
to $R_{\rm em}$; vulcan-forward docs/method.md) and $F_{\star,\nu}$ the host's mean surface flux in each RT band
(`stellar.band_flux`: the grid of "Stellar heterogeneity" at `star_teff_k` and `star_logg_cgs`). One column stands for the
whole dayside. `lnR0` scales the emitting area alone, by $e^{2\,{\rm lnR0}}$, for a dayside whose hot part covers less than
the disk; the column keeps `rp_cm` and its gravity. A bin is the ratio of the planet's photons to the star's, so its
average weighs each band by the star's photons. The chemistry is the transit fit's, on the dayside's own T-P profile, with the case's vulcan3
config for the dayside's stellar angle. The mass, a patchy cloud, a Mie cloud and the stellar heterogeneity are transit
terms, and `config_schema` refuses each. A product CSV holds an eclipse depth as its square root in the `rp/rs` column.

## Stellar heterogeneity

With `stellar_contamination`, unocculted spots or faculae scale the planet's depth by the transit light source factor
(Rackham et al. 2018, eq. 1):

$$\epsilon_\lambda = \frac{1}{1 - f_{\rm het}\,(1 - S_\lambda(T_{\rm het}) / S_\lambda(T_{\rm phot}))},$$

with $f_{\rm het}$ the covering fraction of the heterogeneity outside the transit chord, $T_{\rm het}$ its temperature
and $T_{\rm phot}$ = `star_teff_k` + $\Delta T_{\rm phot}$ the photosphere's, $\Delta T_{\rm phot}$ Gaussian with sigma
`prior_delta_T_phot`. $S_\lambda$ is the mean surface flux in each RT band from the BT-Settl PHOENIX grid of the STScI
reference atlases (Allard et al. 2012; solar metallicity, 100 K steps), interpolated in log g at `star_logg_cgs` when the
pipeline is built and linearly in $\ln S$ in temperature per draw. $\epsilon$ multiplies the native depth before the
binning and the offsets; $f_{\rm het} = 0$ gives $\epsilon = 1$ and the unspotted model. Activity changes between
epochs, so each visit in `het_visits` (a list of the groups observed together) has its own $f_{\rm het}$, sampled as
`f_het_<first group>` with the prior `prior_f_het`; $T_{\rm het}$ and $T_{\rm phot}$ belong to the star and are shared.
Each bin takes the factor of its own visit. A temperature outside the grid gives a non-finite depth, and the draw is
rejected. The grid (`data/stellar/`, outside git) is built once with
`python -m retrieval_framework.stellar --cdbs <grid/phoenix folder>`; `validate_env` checks it and the run target holds
its hash.

## Sampler

A draw that does not certify within `count_max` is rejected, with log L = -inf. A column frozen at `dt_min` is different:
it is a solver failure rather than a verdict on the draw. A warm start that froze is re-solved cold, alone, and that
result stands; each chunk's `termination_reason` is then checked and a cold freeze stops the run with `DtMinFrozenError`. `nautilus_report` and the forward checks re-solve finished runs'
draws and stop the same way. Only a warm run's end-of-run spot-check counts a frozen row as not certified ("Warm
starts"). `nautilus_report --spectra 0` still writes the certificate and the figures that need no solve.

Stock nautilus-sampler 1.0.6 (Lange 2023) with its default networks, `N_NETWORKS` ReLU MLPs, $n_{\rm update} = n_{\rm live}/2$,
exploration until `f_live = F_LIVE`, bounds enlarged by `ENLARGE_PER_DIM`, and the exploration phase discarded
(`DISCARD_EXPLORATION`, the unbiased estimator; keeping it biased log Z by about -0.2 on surrogates of the W39b posterior).
Each sampling-phase batch goes to one shell, as in stock nautilus. nautilus samples the unit cube; $u = {\rm logit}(z)$ is the
retrieval's own u-space, so theta follows the box prior exactly. `validate_env` refuses a fork (SiLU networks,
spread_batch) that carried the same version string.

The shipped specs set `n_batch` to three times the lanes, so a lane whose column certifies refills from the same batch.
Padding and out-of-window draws cost no solve: a chunk shorter than `n_batch` is filled with copies of its last row, and the
evaluator masks those and every T-P-invalid row. The RT runs only on the rows whose log L can be kept.

Lanes are `cfg.cold_lanes`, the number that runs under every solver; the ffi solver's one-buffer kernels keep three per
SM resident, so the GH200 specs state 528. `--dry-run` prints the lanes and the batch width.

### Warm starts

Every spec states `sampler.warm_starts`; no key has a default. With `false` every solve starts cold.

With `warm_starts: true` every certified column becomes an anchor keyed by its unit-cube chemistry and T-P coordinates, and each later solve continues
from the nearest anchor that gives it a physical start; batches before the first certified column run cold. A guess built
from another draw's column can be no physical state for this draw (a negative density, or an
elemental repair factor at or below zero), and the solve then ends at step zero: so the engine's own start test
(`warm_start_ok`, no solve) is applied to the `WARM_START_TRIES` nearest anchors, nearest first, and the first that passes
is taken. A draw with none keeps its nearest anchor and is rejected at step zero; the tally counts both
(`warm_start_moved`, `warm_start_none`). The certified state and which draws are rejected
then depend on the evaluation order at the convergence tolerance. Anchors are written inside the likelihood call, before
nautilus checkpoints the batch, so a job killed in between resumes by redrawing that batch, and the tally counts it twice.
The set is never pruned: `8 nz ni` bytes per certified column (74 KB at `nz` 100 and 93 species), on disk and in memory.

A warm run checks itself, and needs no check after it. Neither check changes a likelihood. A guard past its
limit, or a spot-check that crashed, passed a limit or was skipped by a finished run, ends the run with an error
(`warm_checks.WarmCheckError`, a non-zero exit) once the
posterior, the summary, `spot_check.json` and the certificate are written; `nautilus_report` on such a run writes its
certificate and figures and then ends with the same error. Such a run is not reportable. The certificate's `starts`
block carries both checks, and the warm caveat states each warning.

- A guard on the tally, at the run's end: the share of in-window warm rows with no physical start among the anchors
  tried, above `WARM_NONE_WARN_FRAC`. With no in-window warm row it says so. There is no guard comparing warm with cold
  step-cap rejections: a warm run's cold rows are its first batches, before any anchor, drawn from the whole prior,
  while its warm rows sit near the posterior, so such a guard would compare prior with posterior. The spot-check's
  cold solve of rejected warm rows measures that question on the same draws.
- A spot-check once the posterior is written. Up to `SPOT_CHECK_REJECTED_ROWS` warm rows rejected at the step cap
  (`rejected/`, class 1), and posterior rows drawn by weight to fill the rest of one batch of `n_batch` (never fewer
  than `SPOT_CHECK_POSTERIOR_ROWS`), are solved cold by the run's own cold evaluator, in padded batches of `n_batch`,
  as a cold batch is. Every posterior row certified warm; only the rows
  that also certify cold are compared. Over them the check gives $|L_{\rm cold} - L_{\rm run}|$ and two shifts, in posterior
  sigma, between the rows reweighted by $\exp(L_{\rm cold} - L_{\rm run})$ and the same rows unweighted. The judged one
  is the largest shift of the mean of a chemistry parameter (`SPOT_CHECK_SHIFT_PARAMS`: $\ln Z$, C/O, $\ln K_{zz}$ and
  S/O); above `SPOT_CHECK_SHIFT_SIGMA` it fails the check. The means are of the sampled coordinates, so of
  $\ln$ C/O and $\ln$ S/O. The largest shift of a 16th, 50th or 84th percentile of any parameter, through the same
  quantile rule, is reported: a percentile of weighted points jumps when one row gains weight, so it is too noisy to
  judge. The share of the rows the reweighting effectively keeps, $(\sum r)^2 / (n \sum r^2)$, fails the check below
  `SPOT_CHECK_MIN_ESS_FRAC`, where a few rows carry the comparison. The check finds a bias of 0.2 sigma in most runs
  and one of 0.1 sigma in few (notes "Warm starts"). The posterior rows that do not certify cold at the run's
  `count_max`, frozen ones included, are solved cold once more at `SPOT_CHECK_SECOND_CAP_FACTOR` times it and with
  `atol` at `SPOT_CHECK_SECOND_ATOL` (the maintainer decided both), on a second build of the run's pipeline
  (`chunks.cold_log_l_at_cap`). `atol` is the density below which vulcan3 drops a gas from the step-size error and from
  the certificate. At low Kzz, trace gases near the photochemical front hold a cold start at tiny steps until the cap;
  with the looser floor the same start takes normal steps and ends on the column the run found (notes "Warm starts").
  Both are constants of a build, so the run's vulcan3 config is copied into the run directory as
  `spot_check_vulcan_cfg.yaml` with `count_max` and `atol` alone changed, and the build gets the run's own
  observations. It is built only when a row was lost, and it is refused unless the run's case files are the ones its manifest names (`provenance.check_case_file`), its
  config parses to the run's copy with those two keys alone changed and is the file it loaded (by sha256), its cap is
  the one asked for, and its target manifest is the run's but for the config's name, path and sha256. A row
  certified in this second solve counts as certified cold and enters the comparison above with its second cold log L,
  since the limit below exists because a shift on fewer rows rests on few rows, and the rows lost at the run's cap
  are not a random subset (they sit low in Kzz). `spot_check.json` and the report give how many rows were sent to the
  second solve, how many it certified and how far their log L is from the run's. The posterior rows that do not
  certify in either solve are lost:
  counted apart, with their share of the posterior weight, estimated from the draws (each row drawn by weight, with
  replacement, carries an equal share). Left in the comparison at weight 0, they would shift the quantiles by their
  absence alone. A share above `SPOT_CHECK_LOST_WARN_FRAC` fails the check, since the shift then rests on few rows.
  The rejected rows give how many certify cold at the run's cap and how many land above the posterior's 1% log-L
  point, with no limit, and are not solved again. A column frozen at `dt_min` in either cold solve does not stop the
  check, as it stops a run's chunk: it is a row that does not certify, and the frozen rows are counted. The check runs
  only if the run's first cold batch time, per batch of rows, plus `SPOT_CHECK_SECOND_CAP_FACTOR` times that time per
  batch of posterior rows (the second solve if every posterior row were lost), ends `SPOT_CHECK_END_MARGIN_S` before the job's
  wall (the governor plus `JOB_HEADROOM_S`), and the second solve runs only if the same estimate for the rows actually lost still fits after
  the first; otherwise the check is skipped with the reason, and an error is recorded, not raised. Every weight and
  parameter in the posterior file must be finite, as must each drawn row's log L and unit-cube point, since all enter
  the posterior's moments or the cold solve, and so must the shift and effective-sample share computed. Each check
  first removes an earlier attempt's `spot_check_rows.npz` and `spot_check_vulcan_cfg.yaml`.

Not covered: a change of the joint shape that leaves every marginal (no planet is run both warm and cold), and the
draws a warm run rejects at its step cap beyond that sample, which are not solved cold per run. In three
first-campaign runs every such draw, solved cold and put back, moved no 16th, 50th or 84th percentile by more than 0.08
sigma, and the lower edge of Kzz by 0.07 dex at most (notes "Warm starts"). The draws whose warm start was not physical,
at low Kzz, moved it by up to 0.43 sigma: the start choice above removes them, and the guard counts any left.

### Startup check

The first chunk of a fresh run (cold, box-prior draws) stops the run, before any anchor or checkpoint is written, if no draw
was kept or if a decade of log10 Kzz at the case's reference pressure holds `STARTUP_MIN_DRAWS` or more in-window draws and
none certified, so a prior region the solver cannot certify is refused in minutes.

### Output files

In `output/<case>/<name>_nautilus`: the run's identity, written at every start (`config.json`, `observations.npz`,
`target_manifest.json`, `target_digest.txt`, the spec as `spec.yaml` and its vulcan3 config as `vulcan_cfg.yaml`);
`run.lock`, which the running job holds (`fcntl.flock`) so a second run on the directory is refused;
`run.log`;
`nautilus_checkpoint.hdf5`, rewritten every iteration; `anchors/`, one npz of certified
columns per batch; `rejected/`, one npz per chunk of the rejected draws (`z`, class `cls` 0 T-P out, 1 exhausted, 2 stalled,
3 non-finite, `acc`, `warm`); with integrated nuisances `nuisance/`, one npz per chunk of the certified rows (`z`, `log_l`,
`stats`); `batches.jsonl`, each chunk's wall time, start mode and accepted steps; `nautilus_tally.json`, the rejection and
warm-start counts summed over jobs. A finished run adds `nautilus_posterior.npz` (the weighted points, the equal-weight samples and the stated prior: each parameter's kind and bounds and the prior's log density at each point, which a population model reweights by), `nautilus_summary.json` (with a warm
run's guard and spot-check), a warm run's `spot_check.json` and `spot_check_rows.npz` (each row the check solved: its index in the posterior, its run and cold log L, and a posterior row's second cold log L when it was solved again) with, when a row was solved again, `spot_check_vulcan_cfg.yaml`, and `nautilus_certificate.json`. The run stops at `cfg.walltime_seconds` and exits 0 unfinished, unless it wrote a posterior and a warm run's check did not pass; a check it had no time for is recorded as skipped, and the resume makes it. Resubmit with `--resume`.

## Report

`derived_quantities` gives weighted 16/50/84% quantiles of: metallicity as O/H and as total metals (C and S at their own
knobs, with the Lodders 2020 photospheric abundances), C/O (e^c_o times the case's C_H / O_H,
`provenance.baseline_c_to_o`), S/O, the Kzz factor and the absolute log10 Kzz at 1 mbar, the weight near the prior floor,
how far lnKzz narrows (the variance contraction $1 - \sigma^2_\mathrm{post}/\sigma^2_\mathrm{prior}$ of
Betancourt 2018: 0 when the posterior is as wide as the prior, near 1 when it is pinned, negative when it piles at
both edges; rejected draws narrow it too), with the spec's `report_kzz_ceiling_x` the weight above it and the posterior truncated at it,
$T_{\rm int}$ (and `T1bar` in a run that samples it), the posterior weight colder than `constants.COLD_BOTTOM_T_K` at the chemistry bottom (the
case's `P_b`), and the integrated offsets and inflations. `conditioning.conditioning_map` shows where the rejected draws sit, in two
counts. Per parameter, the rejected fraction of the evaluated proposals in ten bins: nautilus concentrates those where
the likelihood is high, so this is not a share of the prior. Its `prior_batch` block counts the first batch alone, in
fifths of the lnKzz, s_o, lnZ and c_o priors: that batch is drawn from the prior, so its rejected fraction is the share
of the prior the chemistry removes. A rejected draw has zero likelihood for the whole run, so the prior a posterior was
drawn against is the stated box less those shares, and a deficit of posterior weight where the share is large (low
Kzz, high S/O, high metallicity) is not a measurement by itself. The T-P window removes draws evenly in those four
parameters and reshapes only the T-P priors. The
certificate's caveats name every network species the run gives no opacity whose mean gas VMR (condensed reservoirs left
out, as in the RT) over 1e-5 to 1e-2 bar exceeds 1e-4 in a re-solved draw (`--spectra N`), the rule of
jwst-transit-authority's `certify.unmodeled_absorbers`; when no re-solved draw certified, or no layer lies in that band,
they say the check was not performed and why.

`fit_quality.best_chi2` states how well the model fits at the quoted errors, for a run with integrated nuisances. Each
certified evaluation logged $R_g$ and $S_g$ in the fit's group order (config.json's `instrument_groups`, the offset
reference first); with the group weight $W_g = \sum 1/\sigma_0^2$ (with `obs_correlation`, $\mathbf{1}^T C_g^{-1} \mathbf{1}$), no
inflation and the offset $o_g$ at its best value inside its prior, $\chi^2_g = S_g - 2 o_g R_g + o_g^2 W_g$. The certificate's
`fit_quality` block gives the evaluation with the smallest $\sum_g \chi^2_g$: each group's $\chi^2$, bin count,
probability and offset, and the same over every bin. The bin count is the degrees of freedom: no fitted parameter is
subtracted, which can only raise the probability. A probability under `fit_quality.WARN_P` adds a warning to the caveat
and stops nothing. An inferred noise inflation absorbs a misfit and leaves the posterior looking sound; this block is
where the misfit shows, and two models fitted to the same data compare by it directly.

Model spectra (`--spectra N`) cost the pipeline build and compile plus one batched cold two-stage solve of N columns and N RTs,
about one likelihood batch of the run at width N. A draw whose cold solve does not certify is left out of the bands and counted
in the log. Draws and spectra go to `nautilus_spectra.npz`.

## Validation scripts

### e2e_check

Rungs, top to bottom; batch rungs run on the run's GPU, and an unlisted setting keeps the spec's value:

| Rung | Change |
|---|---|
| `production` | The spec's runtime and lanes, one batch of every draw through the production cold evaluator |
| `shuffled` | The draws in another order; production against shuffled is the noise floor between two equivalent solves |
| `fast` | `XLA_FLAGS` unset, the codegen chemistry RHS and the fast solver (JAX scans) in place of the CUDA kernel |
| `solo_cpu` | Each draw alone, fast and codegen, on the CPU |
| `reference_cpu` | The reference solver on the CPU: the parity pair behind the VULCAN 2 gates |

The draws are `--draws` seeded in-window prior draws with the first rows replaced by designed corners. `--rows a:b` solves a
slice; `--u-from <npz>` takes the set from that file, so a CPU machine solves the GPU's draws row for row. `--posterior <out_dir>`
draws from a finished run's weighted posterior, keeping each row's run log L.

`compare` reports, over the draws both sides certify, the worst bin shift and the total displacement
$D = \sqrt{\sum (\delta\mu/\sigma)^2}$, $|\delta\log_{10}{\rm VMR}|$ of the six species at $10^{-5}$ to 1 bar, $|\delta\log L|$ on the
draws within 50 nats of the best, and every certificate mismatch. Gates, provisional: worst bin 0.1 sigma, $D$ 0.5, 95th
percentile 0.03 dex and worst 0.1 dex, $|\delta\log L|$ 0.5, no certificate mismatch among the draws within 50 nats of the best
(judged on the side that certifies the draw; every mismatch is still listed). An exceedance is a disagreement to explain,
not a verdict by itself.

### posterior_forward_check variants

| Variant | Change |
|---|---|
| `base` | The run's own model |
| `dayside` | Dayside-average photochemistry geometry: `sl_angle` acos(0.5), `f_diurnal` 0.5 |
| `twolimb` | Two Guillot limbs at Tirr -/+ `TWO_LIMB_DTIRR_K`, depths averaged |
| `mass` | The RT's planet mass at $M_0 (1 \pm \sigma)$, $\sigma$ = `prior_lnM_sigma` (the run's), on the base columns: the chemistry is not re-solved, so the shift is the RT's part of the mass response only |
| `spot` | The transit-light-source factor of a spotted star: `--spot-t-phot`, `--spot-dt`, `--spot-f`, required |

Every validation artifact records the case's own data identity: the product files its config names and the run's
`observations.npz` where there is one. `e2e_check.py --results` defaults to the spec's case folder for `solve` (with `--posterior`, to that run's
`validation/` folder) and to the folder of the first input for `compare`. A draw the engine refuses to start (a repair factor not > 0) is a
FAIL row of `elemental_audit.py`, with the refusal recorded.

The GPU validation set takes the case to measure: `elemental_audit.py`, `resolution_ladder.py`, `top_pressure_ladder.py`
and `opacity_leave_one_out.py` each need `--spec runs/<case>/<name>.yaml` and write to `output/<case>/validation/`. The
elemental audit draws the case's whole chemistry block, `s_o` and `lnM` included when the case infers them (`lnM`
from its prior through `make_uspace`). The
resolution ladder's rungs are the case's `art_nlayer` times 1, 1.5 and 2.25, rounded up (67, 101, 151 for 67).
`posterior_forward_check.py` writes its solves and their comparison into the run's own `validation/` folder.

## Glossary

| Symbol | Meaning |
|---|---|
| `lnZ`, `c_o`, `s_o` | ln of the metallicity, C/O and S/O multiples of the baseline |
| `lnKzz` | ln of the eddy-diffusion multiple |
| `Tirr`, `Tint` | Irradiation and interior temperature |
| `T1bar` | The temperature at a deep level, an option in place of `Tint` that the survey does not use |
| `lnR0`, `lnM` | ln of the radius multiple (the RT only) and of the mass multiple (the chemistry and the RT) |
| `phi` | The cloud fraction of the limb (`cloud_fraction`) |
| `B`, `O_*`, `N`, `Nm` | Binning, offset and group matrices |
| `R`, `S`, `G`, `W` | The group statistics of the integrated nuisances, the group count, the group weight |
| `b`, `o_g`, `K` | A noise inflation, group g's offset, the trapezoid node count in $\log_{10} b$ |
| `U`, `Y`, `Z`, `C_`, `L`, `Theta`, `AUX`, `CD` | Batched u, columns, unit-cube points, chemistry blocks, log L, theta, profiles, `ConvDiag` |
| `T`, `P`, `M` | Temperature, pressure, planet mass |
| `X` | An abundance: the condensate's mass fraction (`log10X_mie`) |

## References

- Allard, F., Homeier, D., & Freytag, B. 2012, Phil. Trans. R. Soc. A, 370, 2765
- Carter, A. L., May, E. M., et al. 2024, Nature Astronomy, 8, 1008
- Guillot, T. 2010, A&A, 520, A27
- Kawahara, H., et al. 2022, ApJS, 258, 31
- Lange, J. U. 2023, MNRAS, 525, 3181, doi:10.1093/mnras/stad2441
- Line, M. R., et al. 2015, ApJ, 807, 183, doi:10.1088/0004-637X/807/2/183
- Lodders, K. 2020, Oxford Research Encyclopedia of Planetary Science, doi:10.1093/acrefore/9780190647926.013.145
- Line, M. R., & Parmentier, V. 2016, ApJ, 820, 78, doi:10.3847/0004-637X/820/1/78
- Rackham, B. V., Apai, D., & Giampapa, M. S. 2018, ApJ, 853, 122
- Tsai, S.-M., et al. 2021, ApJ, 923, 264
- Welbanks, L., et al. 2024, Nature, 630, 836
