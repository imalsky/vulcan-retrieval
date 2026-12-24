# Architecture

This page follows one run through `retrieval_framework` and names where it can stop. The module map is in
[method.md](method.md), section "Modules". The methods are in [method.md](method.md). This page does not repeat them.
The commands and functions are in [api.md](api.md), and every key is in [settings.md](settings.md).

## Packages

The code is three packages. Each one depends on the one before it: `vulcan3` <- `vulcan-forward` <-
`vulcan-retrieval`. [The code](code.md) describes each.

| Package | Import | Holds | This package calls |
|---|---|---|---|
| vulcan3 | `vulcan3` | The chemistry solver, the reaction networks, the vulcan3 configs | Through the engine. Directly: `DtMinFrozenError`, `vulcan3.state.TERM_DT_MIN_FROZEN` |
| vulcan-forward | `vulcan_forward` | The engine: the chemistry model, the ExoJAX RT, the data layout, the exojax pin | `vulcan_chem.build_chem_model`, `vulcan_chem.select_network`, `exojax_rt.build_rt_model`, `interp_map.make_to_art`, `paths`, `constants` |
| vulcan-retrieval | `retrieval_framework` | The spec, the likelihood, the sampler driver, the report | |

Outside codes: ExoJAX, through the engine; nautilus-sampler, in `run_nautilus`; exogibbs, through vulcan3's cold
start. `validate_env` checks every version against `pyproject.toml`.

## Data flow of one run

```text
spec YAML -> load_spec -> Spec(cfg: Config, sampler: Sampler, runtime: Runtime)
  -> export_runtime -> export_network -> build_pipeline -> RetrievalForward, Pipeline
  -> set_observations -> make_loglike (chunks, lane queue, RT, likelihood) -> nautilus
  -> output files -> nautilus_report
```

1. **Spec.** `run_setup.load_spec` reads the YAML file (`provenance.load_yaml` refuses a key stated twice). It builds
   `Runtime` and `Sampler`, then `Config` from the `config` block, and checks the key sets against `case_keys`. It
   calls `config_schema.validate_config`, which reads the case's vulcan3 config through `provenance.run_case`. It
   sets `cfg.out_dir` from the file name. It imports no jax and writes nothing.
2. **Dry run.** `run_nautilus --dry-run` stops here. It prints `describe_config`, the two blocks, the output folder and
   the lanes and batch width.
3. **Process state.** `run_setup.export_runtime` writes the runtime block into the environment.
   `config_schema.export_network` hands the case's network and elements to the engine's `select_network`.
4. **Run folder.** `run_setup.check_run_dir` checks the folder against `--resume`. `run_setup.lock_run_dir` holds
   `run.lock` to the end of the job. `run_setup.setup_logging` adds `run.log`.
5. **Model.** `pipeline.build_pipeline` calls `retrieval_forward.build_retrieval_forward`. That builds the engine's
   settings with `Config.profile`, the T-P model (`tp_profile.build_tp_model`), the chemistry model and the RT model,
   and runs the build's refusals. `Pipeline` then builds the observation grid (`observations.get_observation_grid`),
   the binning matrix, the offset design, the integrated-nuisance marginal, the parameter list
   (`config_schema.specs_from_config`) and the map from u to theta (`pipeline.make_uspace`).
6. **Observations.** `run_setup.set_observations` loads the real spectrum (`pipeline.load_real_into_pipe`) or injects a
   synthetic one (`pipeline.generate_observations`). `Pipeline.set_observations` checks them and fingerprints the
   target: `provenance.target_manifest` and its digest.
7. **Identity.** A resume must match the folder's `target_digest.txt`, which also holds the start policy and the
   sampler settings (`NautilusSettings.identity`). The spec and its vulcan3 config must still have the digest they had
   at load (`run_setup.spec_digest`). Then `run_setup.write_run_identity` and the two file copies are written.
8. **Likelihood.** `run_nautilus.make_loglike` takes unit-cube points from nautilus, `[n, n_dim]`, in chunks of
   `n_batch`. Per chunk:
   - `chunks.pad` pads a short chunk with copies of its last row and marks the rows to solve: real rows whose T-P lies
     in the window.
   - A warm run picks each row's start from `anchors.Anchors.nearest_physical`. A cold chunk starts from the baseline.
   - The jitted evaluator from `Pipeline._make_batch_eval` maps u to theta and solves the whole batch's chemistry in
     one call on the lane queue (`RetrievalForward._chem_batch_route`, two stages when cold). It runs the RT only on
     the certified rows, in chunks of `smc_rt_chunk`, and returns log L with the solver statistics.
   - `chunks.verdict` stops the run on a cold column frozen at `dt_min` and sorts the rejected rows by class.
   - The chunk is logged to `batches.jsonl`, `rejected/` and `nuisance/`. Certified columns become anchors. The tally
     is saved after every call.
9. **Sampler.** `run_nautilus.make_sampler` builds the stock `nautilus.Sampler` with the identity prior on the unit
   cube. It runs until `n_eff` or the walltime governor, and checkpoints every iteration.
10. **End of run.** The posterior and summary are written. A warm run's spot-check solves rows again with
    `chunks.cold_log_l`, and the posterior rows it lost once more with `chunks.cold_log_l_at_cap`, a second build of
    the pipeline at a higher step cap and a looser trace-gas floor in the same process; the check fails if that
    build's case files or target differ from the run's beyond those two. `nautilus_report.write_certificate` writes
    the certificate. A guard past its limit, or a spot-check that crashed, passed a limit or was skipped by a finished run, then ends the run with
    `warm_checks.WarmCheckError`.
11. **Report.** `python -m retrieval_framework.nautilus_report` is a separate command. It rebuilds the `Config` from
    `config.json` (`nautilus_report.config_from_json`), re-solves `--spectra N` posterior draws cold
    (`Pipeline.solve_cold`), writes the certificate again and draws the figures (`report_figures.plot`).

## Refusal points

A problem is refused at the first of these points that can see it. The message names the value and the fix.

| Point | Code | Refuses |
|---|---|---|
| Spec load | `run_setup.load_spec`, `config_schema.validate_config`, `provenance.run_case` | An unknown, missing or removed key; a wrong type; a key the mode does not read; a value out of range; an unset planet identity; a vulcan3 config that lacks a key; condensation; a band without its core absorbers; a `baseline_metallicity_solar` that disagrees with the case file; no data source in a run that is not synthetic |
| Submission (NAS) | `tools/submit.py` | Missing input files or too few bins (`run_setup.check_inputs`); `walltime_seconds` not above 0; a job longer than the queue allows; an output folder named twice; a fresh run into a folder that holds a run or that a held job writes; an unset `PBS_GROUP`; for a launch from `runs/survey/`, any file of that folder whose cloud settings are not the survey's (`SURVEY_CLOUD`) |
| Preflight | `validate_env` | The Python floor; no GPU with `--require-gpu`; a checkout that is not editable or has stale metadata; cross-repo version floors; the exojax pin; the spec's inputs; missing k-tables or CIA; a missing aerosol table or stellar grid; exogibbs; a nautilus that is not the stock release |
| Job start | `python -m retrieval_framework.run_setup <spec> --digest` | A spec or vulcan3 config edited after submission |
| Run start | `run_nautilus.main` | An environment value that disagrees with the runtime block; jax or vulcan3 imported before the export; a resume with no checkpoint, tally, anchors or nuisance file; a fresh run into a used folder; a folder another run holds; the build's refusals (condensation, a Mie radius prior outside the table, fewer than two bins, a visit with no bin); a synthetic truth outside its prior or uncertified; a resume across a change of target; a spec changed while the run started |
| First chunk | `run_nautilus.startup_check` | No draw kept; a decade of log10 Kzz with `STARTUP_MIN_DRAWS` or more in-window draws and none certified |
| Every chunk | `chunks.verdict` | A cold column frozen at `dt_min` (`DtMinFrozenError`) |

## Import order and process state

- Importing `retrieval_framework`, `config_schema`, `case_keys`, `run_setup`, `provenance`, `constants` or `hardware`
  loads no jax.
- vulcan3 freezes its solver settings (`VULCAN3_SOLVER`, `VULCAN3_CHEM_RHS`, `VULCAN3_BT_BUFFERS`) and its network at
  its first import. The order is:
  1. `run_setup.export_runtime`. It refuses when jax or vulcan3 is already imported.
  2. `config_schema.export_network`. It imports the engine, and with it jax. The engine refuses a second network in
     one process.
  3. `pipeline.build_pipeline`, which calls `export_network` itself.
  4. `retrieval_forward` imports `vulcan_forward.vulcan_chem` before ExoJAX. The engine raises if ExoJAX came first.
- Importing `retrieval_framework.forward.config` hands the engine its data root, `<repo>/data`. It raises when the
  data tree is not found. `retrieval_forward` imports it first.
- A process re-solving a finished run names that run's network: `nautilus_report` reads `config.json`, then calls
  `export_network`. It also calls `hardware.choose_solver`, which sets `VULCAN3_SOLVER` when it is unset.
- `Pipeline.set_observations` bakes the observations into the compiled likelihood, once. A second call raises. Another
  dataset needs another pipeline.
- A step cap and `atol` are constants of a build. The spot-check's second solve builds a second pipeline in the run's
  process, on the same network, and both stay in memory, the opacity tables and compiled programs included.
- The chemistry is float64.
- The modules log to the `retrieval` logger. Only the commands set up handlers (`run_setup.setup_logging`).

## Output folder

A spec at `runs/<case>/<name>.yaml` writes to `output/<case>/<name>_nautilus/` (`run_setup.output_base`). What each
file holds is in [method.md](method.md), section "Output files".

| File | Written by | When |
|---|---|---|
| `config.json`, `observations.npz`, `target_manifest.json` | `run_setup.write_run_identity` | Every start |
| `spec.yaml`, `vulcan_cfg.yaml` (`provenance.CASE_FILE`) | `run_nautilus` | Every start |
| `target_digest.txt` | `run_nautilus` | Every start |
| `run.lock` | `run_setup.lock_run_dir` | Held while a run writes the folder |
| `run.log` | `run_setup.setup_logging` | Appended by every job |
| `nautilus_checkpoint.hdf5` | nautilus | Every iteration |
| `nautilus_tally.json` (`run_setup.TALLY_FILE`) | the likelihood | After every call |
| `batches.jsonl`, `rejected/rejected_*.npz` | `run_nautilus.make_loglike` | Every chunk |
| `anchors/anchors_*.npz` | `anchors.Anchors` | Every chunk of a warm run |
| `nuisance/nuisance_*.npz` | `run_nautilus.make_loglike` | Every chunk, with `integrate_nuisance` |
| `nautilus_posterior.npz`, `nautilus_summary.json` | `run_nautilus` | A finished run, or one stopped after every shell was refilled |
| `spot_check.json` (`warm_checks.SPOT_CHECK_FILE`) | `warm_checks.spot_check` | The end of a warm run |
| `spot_check_rows.npz` (`warm_checks.SPOT_ROWS_FILE`) | `warm_checks.spot_check` | The end of a warm run, when the spot-check solved its rows |
| `spot_check_vulcan_cfg.yaml` (`warm_checks.SPOT_CASE_FILE`) | `chunks.cold_log_l_at_cap` | The end of a warm run, when the spot-check solved a lost row again |
| `nautilus_certificate.json` (`nautilus_report.CERT_FILE`) | `nautilus_report.write_certificate` | The end of a run, and every report |
| `nautilus_spectra.npz` | `nautilus_report` | A report with `--spectra` above 0 |
| `plots/corner.png`, `plots/tp_posterior.png`, `plots/spectrum_fit.png` | `report_figures.plot` | Every report; the spectrum only with spectra |
| `jobs/jobs.txt` and the PBS logs | `tools/submit.py`, `tools/run_nas.pbs` | Every NAS submission |
| `validation/` | the validation scripts | When they run on the run |

## Where inputs live

- **The data tree** is `<repo>/data` (`forward.config.DATA_DIR`). The repository is found from the editable install,
  or from `$VULCAN_PROJECT_ROOT/vulcan-retrieval`. Tracked: the observed spectra (`data/cm24_wasp39b/`), the WASP-39b
  case's vulcan3 configs (`data/w39b_smc_retrieval/`) and the survey's inputs (`data/survey/<case>/`). Not tracked:
  the k-tables (`data/exomolop/`), the CIA (`data/opacity_cache/`), the aerosol tables (`data/aerosol/`) and the
  stellar grid (`data/stellar/`, `stellar.grid_path`). [Install](install.md) fetches them.
- **The engine's data root** is the same tree. `forward.config` sets it with `vulcan_forward.paths.set_data_root`,
  which takes precedence over `$VULCAN_FORWARD_DATA`.
- **The vulcan3 config** that `vulcan_cfg_name` names resolves as vulcan3 resolves it: a path or a `.yaml` name from
  the working folder, else `configs/<name>.yaml` there, else the packaged config (`provenance.case_config`). Its own
  files resolve from the working folder, else from the vulcan3 package (`provenance.case_data_file`). Run from the
  repository root.
- **The data source** `obs_dir` resolves from the repository root when it is relative.
