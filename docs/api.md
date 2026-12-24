# API

The commands and the Python entry points of `retrieval_framework`, in the order of a run. The package's own
`__all__` exports only `__version__`. Each module declares its public names in its own `__all__`. A name that starts
with `_` is internal; `Pipeline._make_batch_eval` is listed because the run calls it. Every key is in
[settings.md](settings.md). The order of a run and the module roles are in [architecture.md](architecture.md) and
[method.md](method.md), section "Modules".

Rules that hold for every function below:

- A bad file, key or value raises `ValueError`, and a wrong type at load `TypeError`. A missing file raises
  `FileNotFoundError`. A state a run cannot go on from raises `RuntimeError`. The message names the value and the fix.
  Nothing is clipped or filled in.
- Depths are fractions, not ppm. Wavelengths are in um, pressures in bar, temperatures in K, Kzz in cm^2 s^-1, number
  densities in cm^-3. `n_dim` is the parameter count, `n_bin` the data bins, `nband` the native RT bands, `nz` the
  chemistry layers and `ni` the species.
- Call `run_setup.export_runtime` before anything imports jax or vulcan3 (see [architecture.md](architecture.md),
  section "Import order and process state").

## Commands

Run every command from the repository root.

| Command | Arguments | What it does |
|---|---|---|
| `python -m retrieval_framework.run_nautilus <spec>` | `--resume`: continue the checkpoint in the run's folder. `--dry-run`: print the settings and exit, with no jax. | Runs the spec to its certificate. A run stopped by `walltime_seconds` writes its checkpoint and exits 0, unless a warm run's check did not pass ("Warm starts" in `method.md`). The dry run ends with the line `lanes: <cold_lanes>   batch: <n_batch> points`. |
| `python -m retrieval_framework.nautilus_report <out_dir>` | `--spectra N`: posterior draws to re-solve for the spectrum figure, default 32. 0 builds no forward model and draws no spectrum figure. | Writes `nautilus_certificate.json` and `plots/`. A draw frozen at `dt_min` stops it. |
| `python -m retrieval_framework.validate_env <project_root>` | `--require-gpu`: fail unless JAX runs on a GPU. `--spec <file>`: the spec whose inputs to check, default `runs/w39b_smc_retrieval/wasp39_test1.yaml`. | Checks the environment and prints one line per check. Exit 0 when all pass, 1 otherwise. `<project_root>` holds `vulcan-retrieval`, `vulcan-forward` and the vulcan3 checkout, named `VULCAN3` or `VULCAN-JAX`. |
| `python -m retrieval_framework.run_setup <spec>` | `--digest D`: refuse a spec whose `spec_digest` is no longer `D`. | Prints the runtime block as shell `export` and `unset` lines. The NAS job runs it. |
| `python -m retrieval_framework.stellar --cdbs <dir>` | `--out <file>`: default `data/stellar/` of the data tree. | Builds the stellar grid from the reference atlases' `grid/phoenix` folder, once. |
| `python tools/submit.py <spec> [<spec> ...]` | `--nodes N`: nodes in the job, 1 to `QUEUE_NODES`, at most one per spec. `--queue gpu_long` or `gpu_normal`: the GH200 queue, `gpu_long` unless given. `--resume`. `--dry-run`: print the qsub line and submit nothing. | NAS only. Checks every spec and its inputs, builds the qsub line, submits and records it in each `<out_dir>/jobs/jobs.txt`. Needs `PBS_GROUP`. |

## Load a spec

Module `run_setup`. Imports no jax.

| Function | Arguments | Returns |
|---|---|---|
| `load_spec(path)` | `path`: the spec file, `.yaml` or `.yml` | `Spec(path, name, cfg, sampler, runtime)`: `cfg` a `config_schema.Config`, `sampler` a `Sampler`, `runtime` a `Runtime`. Writes nothing. |
| `export_runtime(rt)` | `rt`: a `Runtime` | None. Writes the block into `os.environ`. Raises `RuntimeError` if jax or vulcan3 is imported, or a variable holds another value. |
| `runtime_env_updates(rt, environ)` | a `Runtime`, a mapping | `{variable: value or None}`, checked against `environ` as `export_runtime` checks it. |
| `check_inputs(cfg)` | a `Config` | None. Raises `FileNotFoundError` for a missing network, atmosphere, stellar-flux or product file, and `ValueError` for fewer than `constants.MIN_REAL_BINS` bins or a group with none. |
| `check_run_dir(out, resume, warm, nuisance)` | the run folder; three flags | None. Raises `FileNotFoundError` for a resume with no checkpoint, tally, anchors or nuisance file, and `FileExistsError` for a fresh run into a used folder. |
| `lock_run_dir(out)` | the run folder, which exists | A context manager that holds `run.lock`. Raises `RuntimeError` if another process holds it. |
| `spec_digest(spec)`, `files_digest(spec_file, case_file)` | a `Spec`; or two paths | The sha256 of the spec's bytes and of its vulcan3 config's bytes. |
| `set_observations(cfg, pipe, P)` | a `Config`, a `Pipeline`, the module `retrieval_framework.pipeline` | The arrays of `observations.npz`. Loads the real spectrum, or injects a synthetic one with `generate_observations`. |
| `write_run_identity(cfg, pipe, spec, obs_save)` | as named | None. Writes `config.json`, `observations.npz` and `target_manifest.json`. |
| `output_base(run_dir)` | the spec's folder | `<repo>/output/<case>/` for a spec under `<repo>/runs/`, else `<run_dir>/output`. |
| `setup_logging(log_file=None, mode="a")` | a log file | None. Logs at INFO to stderr, and to the file. |

## Configuration

Modules `config_schema` and `case_keys`. Import no jax.

| Name | Arguments | Returns |
|---|---|---|
| `Config` | keyword fields ([settings.md](settings.md)) | A frozen dataclass. No field has a default value. |
| `Config.profile()` | | The engine's settings dict, keys in `vulcan_forward.constants.PROFILE_KEYS`. The chemistry keys come from the vulcan3 config. |
| `validate_config(cfg)` | a `Config` | None. Raises `ValueError` naming the setting. |
| `active_parameters(cfg, groups=None)` | a `Config`; the ordered instrument groups | `list[Parameter]` in theta order: `name`, `label`, `kind`, `prior_key`, `truth_key`, `prior_type`. The one place a mode decides what is sampled. |
| `specs_from_config(cfg, groups=None)` | as above | `list[ParamSpec]`: `name`, `label`, `prior_type`, `lo`, `hi`, `truth`, `kind`. A `gaussian` prior has `lo` the mean, 0, and `hi` the sigma; an `exp_gaussian` (the mass: $e^\theta$ normal with mean 1, cut at 0) has `lo` 0 and `hi` the sigma. An unset truth is NaN. |
| `chem_extras(cfg)` | a `Config` | The engine's optional chemistry entries in its order: `"s_o"` with `infer_s_o`, then `"lnM"` with `infer_lnM`. |
| `export_network(cfg)` | a `Config` that `validate_config` accepts | None. Hands the network to the engine. Imports jax. Raises `RuntimeError` when the process holds another network. |
| `describe_config(cfg, name="")` | a `Config`; the spec's name | The settings banner every command logs. |
| `check_truths(specs, *, tp_ok)` | `list[ParamSpec]`; whether the truth's T-P is in the window | None. Raises `ValueError` for a truth the sampler cannot reach. |
| `need(value, key)` | a field value; its name | `value`. Raises `ValueError` when it is None. |
| `has_powerlaw(cfg)`, `has_mie(cfg)` | a `Config` | Whether the cloud model has that term. |
| `case_keys.required_keys(cfg)` | a `Config` | The keys it must state a value for: `CASE_KEYS` but the nullable ones, its parameters' priors (and truths when synthetic), and its `MODE_KEYS`. |
| `case_keys.refused_keys(cfg)` | a `Config` | `{key: reason}` for the keys its mode does not read. |
| `case_keys.read_parameter_keys(cfg)` | a `Config` | The prior and truth keys it reads. |

## Build the model

Module `pipeline`. Imports jax.

| Name | Arguments | Returns |
|---|---|---|
| `build_pipeline(cfg)` | a `Config` | A `Pipeline` with no observations. Validates the `Config`, names the network, builds the forward model. Raises `ValueError` for condensation in the case, a Mie radius prior outside the installed table, or a visit with no bin; `RuntimeError` for fewer than two bins in the model band. |
| `generate_observations(pipe, seed)` | a `Pipeline`; the noise seed | `dict(depth, sigma, flux_true)`, each `[n_bin]`. Injects them. Raises `ValueError` for a truth outside its prior or the T-P window, and `RuntimeError` for a truth that does not certify or is not finite. |
| `load_real_into_pipe(pipe)` | a `Pipeline` | `dict(depth, sigma)`, each `[n_bin]`, from `pipe.obs`. Injects them. |
| `validate_observations(depth, sigma, n_bin)` | two arrays `[n_bin]`; the length | The two arrays, flat. Raises `ValueError` for a wrong length, a non-finite depth, or a sigma that is not finite and above 0. |
| `make_uspace(specs, dtype)` | `list[ParamSpec]`; the array type | `(theta_from_u, sample_prior_u)`: u = logit(z) of a uniform z draws theta from its prior. |
| `save_npz(path, **arrays)` | | None. Writes atomically and makes the folder. |

`Pipeline` attributes: `names`, `kinds`, `labels`, `prior_types` (`[n_dim]` lists); `n_dim`; `n_chem` and
`n_chem_tp` (the chemistry block, then with the T-P entries); `groups`; `n_bin`; `obs` (`wl`, `wl_lo`, `wl_hi`,
`depth`, `sigma`, `group`, `groups`, and `correlation` with `obs_correlation`); `B` (`[n_bin, nband]`); `param_prior_lo`, `param_prior_hi`, `param_truth`
(`[n_dim]`); `theta_truth`; `fwd` (the `RetrievalForward`); `nuisance` (the integrated-nuisance marginal or None).

| Method | Arguments | Returns |
|---|---|---|
| `set_observations(depth, sigma)` | `[n_bin]` each | None. Sets `target_manifest` and `target_digest`. Raises `RuntimeError` on a second call, and as `validate_observations`. |
| `theta_from_u(u)`, `theta_batch(U)` | `[n_dim]`; `[n, n_dim]` | theta, same shape. `theta_batch` is jitted. |
| `sample_prior_u(rng_key, n_particles)` | a JAX key; the count | u `[n_particles, n_dim]` from the box prior, redrawn where the T-P leaves the window. Raises `RuntimeError` when too few land in the window. |
| `tp_valid(theta)`, `tp_valid_batch(U)` | `[n_dim]`; u `[n, n_dim]` | Whether the T-P is in the window; `[n]` bool. |
| `solve_cold(theta)` | `[n, n_dim]` | `(Y [n, nz, ni], mu [n, n_bin], ok [n])`: the cold columns, their binned depths with no gate, and the likelihood's gate. Raises `DtMinFrozenError` for a column frozen at `dt_min`. |
| `binned_ok_jit(theta)` | `[n_dim]` | `(mu [n_bin], certified)`, from a cold two-stage solve. |
| `observed_depth_from_y_jit(Y, Theta)` | `[n, nz, ni]`, `[n, n_dim]` | `[n, n_bin]`. The only spectrum with no certificate gate: for plots and diagnostics. |
| `rt_args(theta)` | `[n_dim]` | `(lnR0, cloud block, lnM)`; `lnM` is the chemistry block's own entry, or 0 when it is not sampled. |
| `_make_batch_eval(mode)` | `"cold"` or `"warm"` | `eval(U [N, n_dim], Y [N, nz, ni], refs [N, 3], active [N]) -> (L [N], Y_new, refs_new, EvalStats)`. Wrap it in `pipe.fwd.rt.jit`. A rejected row holds `constants.REJECT_LOGL`. |

`EvalStats` fields, each `[N]`: `acc` (accepted steps), `conv_ok` (the certificate), `reason` (the vulcan3
termination code), `last_delta`, and `nuis` (`[N, 2 G]` with integrated nuisances, else None).

## The forward model

Module `retrieval_forward`. `build_retrieval_forward(cfg)` returns a `RetrievalForward`. `chem_theta` is the
chemistry block `[lnZ, c_o, lnKzz, *chem_extras]` then the T-P entries, `[n_chem + n_tp]`.

| Method | Arguments | Returns |
|---|---|---|
| `chem_solve_cold_diag(chem_theta)` | `[n_chem + n_tp]` | `(y [nz, ni], ConvDiag)` of the two-stage cold solve. Stage 2's `ConvDiag` is the certificate. |
| `chem_solve_cold_diag_batch(C_, active=None)` | `[N, n_chem + n_tp]`; `[N]` bool | `(Y [N, nz, ni], ConvDiag per row)`, on the lane queue. |
| `chem_solve_warm_diag_full_batch(C_, Y, lnZ_ref, c_o_ref, s_o_ref, active=None)` | the rows; their carried columns `[N, nz, ni]` and references `[N]` | `(Y [N, nz, ni], ConvDiag per row)`. |
| `aux_from_y(y, chem_theta)` | `[nz, ni]` | `(vmr, vmr_h2, vmr_he, T_art, mmw_art)` on the RT grid: a dict of mixing ratios per RT molecule, H2 and He, T in K, mean molecular weight in amu. |
| `rt_depth(aux, lnR0, cloud=None, lnM=0.0)` | `aux_from_y`'s result | The depth `[nband]` at frozen chemistry. |
| `native_depth_aux(chem_theta, lnR0, cloud=None)` | | `(depth [nband], aux, ok)`: the full chain, with the cold certificate. The RT takes the chemistry's mass (the `lnM` entry of `chem_theta` where it is sampled). |

Attributes: `chem`, `rt`, `tp_model` (the engine's models); `n_chem`, `n_tp`, `chem_extras`; `chem_rtol`;
`y_baseline` (`[nz, ni]`); `wl_um` (`[nband]`); `nu_edges` (`[nband + 1]`, cm^-1); `p_art_bar`, `p_chem_bar`.

## Sample

Module `run_nautilus`.

| Function | Arguments | Returns |
|---|---|---|
| `make_loglike(pipe, n_batch, tally, anchors=None, batch_log=None, prof=None, rejects=None, nuisance=None, startup_kzz=None, slow_lanes=None, cold=None)` | the pipeline; the evaluator width; a dict for the counts; the rest optional (the function's docstring) | `loglike(Z)`: unit-cube points `[n, n_dim]` to log L `[n]`, -inf on every rejection. With `startup_kzz` the first chunk runs `startup_check`. |
| `nautilus_settings(spec)` | a `Spec` | `NautilusSettings(n_live, n_update, n_batch, n_eff, warm, seed)`. |
| `make_sampler(loglike, n_dim, settings, filepath=None, resume=False)` | | The stock `nautilus.Sampler`. |
| `lanes_and_batch(spec)` | a `Spec` | `(cold_lanes, n_batch)`. |
| `startup_check(log10_kzz, in_window, kept, counts)` | `[n]` each; the rejection counts | The log lines. Raises `RuntimeError` (see [method.md](method.md), section "Startup check"). |
| `chunks.cold_log_l(pipe, cold, n_batch, Z)` | the pipeline; the jitted cold evaluator; the width; `[n, n_dim]` | `(log L [n], frozen [n])`, solved cold as a run's cold chunk is. A frozen column stops nothing. |
| `chunks.cold_log_l_at_cap(pipe, n_batch, out, count_max)` | the run's pipeline, with its observations; the width; the run's folder; a step cap | `cold_log_l` on a second build whose vulcan3 config is the run's copy with `count_max` changed and `atol` at `constants.SPOT_CHECK_SECOND_ATOL`, written to `out`. Raises `RuntimeError` if a case file is not the run's, the second config is not the run's copy with those two keys alone changed or not the file loaded, the build lacks the cap, or its target manifest differs from the run's beyond the config's name and bytes (the code state included). |
| `chunks.differing_keys(old, new)` | two target manifests | The dotted keys whose values differ, in the canonical form the digest is taken over. A resume across a target change and the spot-check's second build name them. |

## Report

| Function | Arguments | Returns |
|---|---|---|
| `nautilus_report.certificate(out_dir)` | a finished run's folder | The certificate dict. |
| `nautilus_report.write_certificate(out_dir)` | as above | The path of `nautilus_certificate.json`. |
| `nautilus_report.derived_quantities(out_dir)` | as above | The weighted 16/50/84 % quantiles ([method.md](method.md), section "Report"), or None before the run finishes. |
| `nautilus_report.config_from_json(path)` | a run's `config.json` | Its `Config`, validated. Raises `RuntimeError` for an option this tree no longer builds or a vulcan3 config changed since the run, and `ValueError` for a missing key. |
| `nautilus_report.kzz_at_ref(vulcan_cfg_name, p_bar=KZZ_P_REF_BAR)` | a case; a pressure | The case's base Kzz there. |
| `nautilus_report.log10_kzz_at_report_level(vulcan_cfg_name, lnkzz)` | a case; `[n]` | log10 Kzz `[n]` at `KZZ_P_REF_BAR`. |
| `report_figures.plot(out_dir, spectra=None)` | a run's folder; the re-solved spectra | The written figure paths. |

## Case files and identity

Module `provenance`.

| Function | Arguments | Returns |
|---|---|---|
| `run_case(name)` | a vulcan3 config name or path | Its settings. Raises `ValueError` when it lacks a key of vulcan3's `default.yaml` or a run setting. |
| `case_config(name)` | as above | `(path, settings)`, resolved as vulcan3 resolves it. |
| `write_case_variant(name, dst, **changes)` | a config; the new file; the changed keys | `dst`. A variant of a case is a whole second file. |
| `target_manifest(cfg, pipe)`, `target_digest(cfg, pipe)` | a `Config`; a `Pipeline` with observations | The run target and its sha256. |

`TARGET_FREE_KEYS` holds the `Config` keys a resume may change ([settings.md](settings.md), section "What a resume
may change").

## Example

```python
import numpy as np

from retrieval_framework import run_setup

spec = run_setup.load_spec("runs/w39b_smc_retrieval/smoke.yaml")  # from the repository root
run_setup.export_runtime(spec.runtime)  # before jax or vulcan3 is imported

from retrieval_framework import pipeline

pipe = pipeline.build_pipeline(spec.cfg)  # minutes: the chemistry and the opacities
run_setup.set_observations(spec.cfg, pipe, pipeline)  # smoke.yaml is synthetic: injects at its truth_* values
theta = np.repeat(np.asarray(pipe.theta_truth)[None], 3, axis=0)
theta[:, pipe.names.index("lnZ")] += np.log([1 / 3, 1.0, 3.0])
Y, mu, ok = pipe.solve_cold(theta)  # [3, nz, ni], [3, n_bin], [3]
print(pipe.names, ok)
```

The spec loads as in `run_nautilus --dry-run`. The rest was written from the code and was not run.
[Tutorial 2](tutorials/02_forward_spectrum.md) runs the same calls.
