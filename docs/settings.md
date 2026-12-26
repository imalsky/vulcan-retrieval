# Settings

Every user setting of a run, where it is set, and what the code accepts. A value out of range is refused with the value
and the fix. A key the code does not know is refused by name. No key has a default.

Where a setting is set:

- **The spec**, `runs/<case>/<name>.yaml`: three blocks, `runtime`, `sampler` and `config`. `run_setup.load_spec`
  reads it. [The code](code.md), section "The run file", walks through one.
- **The vulcan3 config** that `vulcan_cfg_name` names: every chemistry setting ("The vulcan3 config a spec names"
  below).
- **The environment**: a few variables ("Environment" below). A run takes no setting from the environment.
- **The command line**: the flags in [api.md](api.md), section "Commands".

## The spec file

- The file ends in `.yaml` or `.yml`. Its stem is the run's name. A spec at `runs/<case>/<name>.yaml` writes to
  `output/<case>/<name>_nautilus/`.
- The top level holds exactly `runtime`, `sampler` and `config`, each a mapping (`run_setup.SECTIONS`).
- A spec is one whole file. It takes no key from another file. A variant is a copy with its values changed.
- A key stated twice in one mapping is refused (`provenance.load_yaml`).
- Each value is checked against its field's type. YAML reads `1e11` as text: write `1.0e+11`. A list is read as a
  tuple.

## runtime

Each key sets one environment variable that vulcan3 or JAX reads at import. A spec states all five. `null` means the
variable must be unset. `run_setup.export_runtime` writes them before jax is imported. A variable already set to
another value is refused. [Run on a GPU](gpu.md) says how to choose them.

| Key | Variable | Allowed | Meaning |
|---|---|---|---|
| `solver` | `VULCAN3_SOLVER` | `fast`, `ffi`, `reference` | The block solver of vulcan3 |
| `chem_rhs` | `VULCAN3_CHEM_RHS` | `codegen`, `grouped` | The form of the reaction-rate code |
| `bt_buffers` | `VULCAN3_BT_BUFFERS` | 1, 2 or `null` | A setting of the `ffi` kernel; `null` lets each call choose |
| `gpu_memory_fraction` | `XLA_PYTHON_CLIENT_MEM_FRACTION` | (0, 1] or `null` | The share of GPU memory JAX takes |
| `xla_flags` | `XLA_FLAGS` | text or `null` | Flags for the JAX compiler |

## sampler

The nautilus settings. A spec states all four.

| Key | Allowed | Meaning |
|---|---|---|
| `n_live` | integer, 2 or more | Live points |
| `n_eff` | integer, 1 or more | nautilus stops at this many effective posterior samples |
| `n_batch` | integer, 1 or more | Points per batch: the width of the likelihood evaluator |
| `warm_starts` | `true`, `false` | `true` starts each solve from the nearest certified column ([method.md](method.md), section "Warm starts"); `false` starts every solve cold |

The other nautilus settings are fixed numbers in `constants`: `F_LIVE`, `ENLARGE_PER_DIM`, `N_NETWORKS`,
`DISCARD_EXPLORATION`, and `n_update = n_live // N_LIVE_PER_UPDATE`.

## config

The `config` block holds fields of `config_schema.Config`. A key belongs to one of four groups:

1. **Every spec states it**: `case_keys.CASE_KEYS`, the fields with no `= None`. Two of them may be `null`:
   `obs_dir` and `report_kzz_ceiling_x`.
2. **A mode reads it**: `case_keys.MODE_KEYS`. A spec in that mode states it. A spec in any other mode is refused if
   it states it, since it would change nothing.
3. **A parameter's prior or truth**: from `config_schema.active_parameters`. A spec states the prior of every
   parameter its mode samples. A synthetic run (`generate_synthetic_data: true`) also states each one's truth, and
   `truth_noise_inflation`. Any other prior or truth is refused.
4. **Set by the code**: `out_dir`. It is a field, never a key.

`case_keys.required_keys` and `case_keys.refused_keys` give the sets for one `Config`. [The code](code.md), section
"The options of a fit", explains the keys that choose the model.

### Keys every spec states

| Key | Unit or allowed values | Meaning |
|---|---|---|
| `run_label` | text | Label for figure titles |
| `seed` | integer, 0 or more | The nautilus seed and the synthetic noise seed |
| `vulcan_cfg_name` | a name or a path | The vulcan3 config: the only source of the chemistry settings |
| `molecules` | list of RT molecules | The absorbers of the spectrum. A band without its core absorbers is refused. |
| `nu_min`, `nu_max` | cm^-1 | The model band |
| `art_nlayer` | integer, at least the engine's `ART_NLAYER_MIN` | RT layers |
| `art_pbtm_bar` | bar | The RT bottom. It lies below the case's model top `P_t`, and above its chemistry bottom. |
| `rt_integration` | `simpson`, `trapezoid` | The chord quadrature of the RT |
| `rp_cm` | cm, above 0 | The planet radius at `p_ref_bar` |
| `rstar_cm` | cm, above 0 | The stellar radius |
| `p_ref_bar` | bar, on the RT grid | Where `rp_cm` and `tp_gravity_cgs` apply |
| `tp_gravity_cgs` | cm s^-2, above 0 | The gravity at `rp_cm`, for the T-P profile and the RT |
| `tp_infer_gamma` | bool | Fit `log10gamma`, else use `tp_gamma_fixed` |
| `tp_infer_Tint` | bool | Fit the deep T-P parameter (`tp_deep_param`), else use `tp_Tint_K` |
| `cloud_model` | `powerlaw`, `deck`, `mie`, `powerlaw_mie`, `none` (`config_schema.CLOUD_MODELS`) | The cloud term |
| `infer_cloud_fraction` | bool | Fit a patchy cloud. Needs a cloud. |
| `stellar_contamination` | bool | Fit unocculted spots or faculae |
| `infer_offsets` | bool | Fit an offset for every group but the reference |
| `c_o_prior_shape` | `log`, `linear` | The C/O prior: uniform in dln(C/O), or in C/O |
| `infer_s_o` | bool | Fit S/O. Needs S in the case's `atom_list`. |
| `baseline_metallicity_solar` | x solar | The case file's metallicity. It must match the file's O/H within `constants.BASELINE_METALLICITY_RTOL`. |
| `infer_lnM` | bool | Fit the planet mass, in the chemistry and the RT |
| `prior_lnM_sigma` | fraction, above 0 | The mass's fractional error: M / M0 is normal with mean 1 and this sigma, cut at 0. Stated with the mass fixed too: a forward check reads it. |
| `infer_noise_inflation` | bool | Fit a noise factor |
| `integrate_nuisance` | bool | Integrate the offsets and noise factors out of the likelihood. Needs `infer_offsets` or `infer_noise_inflation`. |
| `generate_synthetic_data` | bool | Fit a spectrum injected at the `truth_*` values |
| `allow_condense_inference` | bool | Allow a case with condensation, refused otherwise. No such retrieval is validated. |
| `obs_dir` | a folder, or `null` | The data source. A relative path is read from the repository root. `null` is the synthetic bin grid, and needs `generate_synthetic_data: true`. |
| `obs_correlation` | an npz in `obs_dir`, or `null` | The correlation matrix of the bins' errors, `correlation` [n_bin, n_bin], with `wl_lo`, `wl_hi` (um), `sigma` (the depth errors it belongs to) and `group` of its rows: the fitted bins in order of wavelength. It needs real data and `integrate_nuisance: true`. `null` is independent bins ([method.md](method.md), "Likelihood") |
| `smc_rt_chunk` | integer, 0 or more | Rows per chunk of the RT; 0 is one chunk |
| `cold_lanes` | integer, 1 or more | Lanes of the chemistry queue |
| `cold_refill_chunk` | integer, 1 or more | Lanes refilled per pass |
| `report_kzz_ceiling_x` | above 0, or `null` | A Kzz ceiling, a multiple of the case's base Kzz, for the report. `null`: none. |
| `walltime_seconds` | s, finite | The walltime governor. At or below 0: no limit. `tools/submit.py` needs it above 0. |

### Keys a mode reads

| Mode | Key | Unit or allowed values | Meaning |
|---|---|---|---|
| `tp_infer_Tint: false` | `tp_Tint_K` | K | The fixed interior temperature |
| `tp_infer_Tint: true` | `tp_deep_param` | `Tint`, `T1bar` | The fitted deep parameter. The survey fits `Tint`. |
| `tp_deep_param: T1bar` | `tp_deep_p_bar` | bar, above 0 | The level of `T1bar` |
| `tp_infer_gamma: false` | `tp_gamma_fixed` | above 0 | The fixed ratio of visible to infrared opacity |
| `infer_noise_inflation: true` | `noise_inflation_per_group` | bool | One noise factor per group, else one for all |
| a data source (`obs_dir`) | `obs_products` | group: list of CSV files | The product files of each group, in `obs_dir` |
| a data source (`obs_dir`) | `combo` | list of groups | The groups fitted, each once |
| a data source (`obs_dir`) | `obs_wl_lo`, `obs_wl_hi` | um | The fit window |
| a data source (`obs_dir`) | `obs_max_bin_R` | 0 or more | Drop product bins finer than this R; 0 drops none |
| `cloud_model: mie` or `powerlaw_mie` | `mie_species` | a name in the engine's `AEROSOL_DENSITY_G_CM3` | The condensate |
| `cloud_model: mie` or `powerlaw_mie` | `mie_ln_sigma` | (0, `AEROSOL_LN_SIGMA_MAX`] | The width in ln r of the size distribution |
| `stellar_contamination: true` or `eclipse: true` | `star_teff_k` | K, inside the stellar grid | The host's effective temperature |
| `stellar_contamination: true` or `eclipse: true` | `star_logg_cgs` | log10 cm s^-2, inside the stellar grid | The host's gravity |
| `stellar_contamination: true` | `het_visits` | list of lists of groups | The visits, each with its own covering fraction. Every fitted group is in one visit. |
| `infer_offsets` with a data source | `offset_reference` | a `combo` group | The group with no offset |
| an eclipse spectrum | `eclipse` | `true` | The data are secondary-eclipse depths ([method.md](method.md), "Eclipse depths"). A transit spec leaves the key out. |

### Priors and truths

A uniform prior is `[lo, hi]`, finite, with `lo < hi`. A Gaussian prior is one number, its sigma, above 0, with mean
0; so is the mass's `exp_gaussian`, where $e^\theta$ = M / M0 has mean 1 and is cut at 0. A synthetic truth must lie
inside its prior (a sigma prior has no edges), and its T-P inside the window. [Method](method.md), section
"Parameters", describes each parameter.

| Parameter | Sampled when | Prior key | Truth key | Prior type, unit |
|---|---|---|---|---|
| `lnZ` | always | `prior_lnZ` | `truth_lnZ` | uniform |
| `c_o` | always | `prior_c_o` | `truth_c_o` | uniform, or `exp_uniform` with `c_o_prior_shape: linear`. An edge above C/O = 1 is a gas-phase C/O: the chemistry holds no graphite. |
| `lnKzz` | always | `prior_lnKzz` | `truth_lnKzz` | uniform |
| `s_o` | `infer_s_o` | `prior_s_o` | `truth_s_o` | uniform |
| `lnM` | `infer_lnM` | `prior_lnM_sigma` | `truth_lnM` | `exp_gaussian`: M / M0 = $e^{\ln M}$ normal with mean 1, cut at 0 |
| `Tirr` | always | `prior_Tirr` | `truth_Tirr` | uniform, K |
| `log10kappa` | always | `prior_log10kappa` | `truth_log10kappa` | uniform, log10 cm^2 g^-1 |
| `log10gamma` | `tp_infer_gamma` | `prior_log10gamma` | `truth_log10gamma` | uniform |
| `Tint` | `tp_deep_param: Tint` | `prior_Tint` | `truth_Tint` | uniform, K |
| `T1bar` | `tp_deep_param: T1bar` | `prior_T1bar` | `truth_T1bar` | uniform, K |
| `lnR0` | always | `prior_lnR0` | `truth_lnR0` | uniform |
| `log10P_deck` | `cloud_model: deck` | `prior_log10P_deck` | `truth_log10P_deck` | uniform, log10 bar |
| `log10kappa_cloud` | `powerlaw` or `powerlaw_mie` | `prior_log10kappa_cloud` | `truth_log10kappa_cloud` | uniform, log10 cm^2 g^-1 at 3.5 um |
| `cloud_alpha` | `powerlaw` or `powerlaw_mie` | `prior_cloud_alpha` | `truth_cloud_alpha` | uniform |
| `log10X_mie` | `mie` or `powerlaw_mie` | `prior_log10X_mie` | `truth_log10X_mie` | uniform, log10 g g^-1 |
| `log10r_mie` | `mie` or `powerlaw_mie` | `prior_log10r_mie` | `truth_log10r_mie` | uniform, log10 um, inside the condensate tables |
| `cloud_fraction` | `infer_cloud_fraction` | `prior_cloud_fraction` | `truth_cloud_fraction` | uniform, inside [0, 1] |
| `f_het_<first group of a visit>` | `stellar_contamination`, one per visit | `prior_f_het` | `truth_f_het` | uniform, 0 <= lo < hi < 1 |
| `T_het` | `stellar_contamination` | `prior_T_het` | `truth_T_het` | uniform, K, inside the stellar grid |
| `delta_T_phot` | `stellar_contamination` | `prior_delta_T_phot` | `truth_delta_T_phot` | Gaussian, K |
| `offset_<group>` | `infer_offsets`, each group but the reference | `prior_offset_ppm` | `truth_offset_ppm` | uniform, ppm |
| `noise_inflation`, or `noise_inflation_<group>` | `infer_noise_inflation` | `prior_noise_inflation` | `truth_noise_inflation` | `log10_uniform`, lo above 0 |

With `integrate_nuisance` the offsets and noise factors are not in theta, but their priors are still read. A
synthetic run states `truth_noise_inflation` in every mode: it scales the injected noise.

### Keys refused by name

| Key | Instead |
|---|---|
| `network`, `atom_list`, `nz`, `use_photo`, `yconv_cri`, `count_min`, `count_max`, `dt_max` | Set it in the vulcan3 config the spec names |
| `art_ptop_bar` | The model top is `P_t` of the vulcan3 config |
| `use_rayleigh` | H2 and He Rayleigh scattering is in every retrieval: drop the key |
| `cfg_overrides` | Copy the vulcan3 config, change the keys there, and name the copy |
| `out_dir` | It comes from the file name |

The list is `run_setup._REMOVED_CONFIG_KEYS`. The top-level keys `base:` and `unset:` are refused too
(`run_setup._REMOVED_SECTIONS`). Any other unknown key, every other vulcan3 key among them, is refused as not a
`Config` field.

### The vulcan3 config a spec names

- It states every key of vulcan3's `configs/default.yaml`, as vulcan3 requires ([The code](code.md), section "The
  vulcan3 config file").
- It states a value for each setting a run reads from it: `network`, `atom_list`, `nz`, `P_t`, `use_photo`,
  `use_condense`, `yconv_cri`, `count_min`, `count_max`, `dt_max` and `rtol` (`provenance.run_case`).
- `P_t` is a round number of bar: the engine converts it to bar and back.
- Its network, atmosphere and stellar-flux files exist (`run_setup.check_inputs`).
- A variant of a case is a whole second file (`provenance.write_case_variant`).

### What a resume may change

`provenance.TARGET_FREE_KEYS`: `out_dir`, `run_label`, `walltime_seconds`, `smc_rt_chunk` and `report_kzz_ceiling_x`.
Every other key, the runtime block, the sampler settings, the start policy and the case's input files belong to the
run target. `run_nautilus --resume` refuses a change of any of them.

## Environment

| Name | Meaning | Read by |
|---|---|---|
| `VULCAN_PROJECT_ROOT` | The folder that holds the `vulcan-retrieval` checkout. Unset, it is found from the editable install. A site-packages install must set it. A missing data tree raises. | `forward.config` |
| `VULCAN_FORWARD_DATA` | The engine's data root. This package sets the root to `<repo>/data` itself, which takes precedence. The value is recorded in the target manifest. | `provenance` |
| `VULCAN3_SOLVER`, `VULCAN3_CHEM_RHS`, `VULCAN3_BT_BUFFERS`, `XLA_PYTHON_CLIENT_MEM_FRACTION`, `XLA_FLAGS` | Set from the `runtime` block. A different value set beforehand is refused. `hardware.choose_solver` (the report) sets `VULCAN3_SOLVER` when it is unset. | `run_setup`, `hardware`, `provenance` |
| `VULCAN3_COM_FILE` | The composition table vulcan3 loads. Read to record it, before vulcan3 is imported. | `provenance` |
| `VULCAN_PROFILE_BATCH` | `k` brackets likelihood batch `k` with the CUDA profiler. Unset or 0: off. | `batch_profiler` |
| `PBS_JOBID` | Written into `run.lock` | `run_setup.lock_run_dir` |
| `PBS_GROUP` | The group a NAS job is charged to. Required. | `tools/submit.py` |
| `CONDA_ENV`, `VULCAN_SCRATCH`, `NVCC`, `NVCC_ARCH` | Passed to the job when set | `tools/submit.py` |
| `VR_SPEC`, `VR_SPEC_DIGEST`, `VR_OUT`, `VR_RESUME` | Set by `tools/submit.py` for `tools/run_nas.pbs`; never by hand | `tools/run_nas.pbs` |

`$VULCAN_FORWARD_OPACITY_CACHE` is the engine's: it moves the CIA cache.

## Fixed numbers

These are constants, each with its unit and reason in `constants.py`, not settings. All of them belong to the run
target (`constants.fixed_values`). Among them: `F_LIVE`, `ENLARGE_PER_DIM`, `N_NETWORKS`, `N_LIVE_PER_UPDATE`,
`DISCARD_EXPLORATION`, `MIN_REAL_BINS`, `SYNTH_R`, `SYNTH_SIGMA_PPM`, `T_EDGE_INSET_K`, `T_CHEM_MAX_K`,
`STARTUP_MIN_DRAWS`, `WARM_START_TRIES`, `JOB_HEADROOM_S`, `SPOT_CHECK_END_MARGIN_S`.
