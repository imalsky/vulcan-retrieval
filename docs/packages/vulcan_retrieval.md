# vulcan-retrieval

vulcan-retrieval is the fit ([GitHub](https://github.com/imalsky/vulcan-retrieval)). It holds the likelihood, the
sampler driver, the run files and the report.

## A run is one file

A run is one YAML file with three blocks: `runtime` (how the engine runs), `sampler` (the nautilus settings) and
`config` (the planet, the data, the forward model and the priors). The file's name is the run's name, and every
output goes to `output/<case>/<name>_nautilus/`. [Tutorial 4](../tutorials/04_run_spec.md) walks through the run file
of the tutorials.

```bash
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/smoke.yaml --dry-run   # the settings, no run
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/smoke.yaml             # run it
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/smoke.yaml --resume    # continue it
python -m retrieval_framework.nautilus_report output/w39b_smc_retrieval/smoke_nautilus    # the report and figures
```

A variant is a second file that names the first as its `base:` and restates only the keys it changes.

## The sampler

The sampler is nautilus (Lange 2023), a nested sampler that proposes points with neural networks. It is the only
sampler. The `sampler` block of the WASP-39b run file:

```yaml
sampler:
  n_live: 1000        # live points
  n_eff: 5000         # nautilus stops at this many effective posterior samples
  n_batch: null       # points per batch; null is 3 for each chemistry lane
  warm_starts: true   # start each solve from a nearby solved atmosphere; false starts every solve from equilibrium
```

Warm starts are faster, but the likelihood then depends slightly on the order of the draws. A warm run checks itself
at its end by solving a sample of its posterior again from equilibrium.

## The options of a fit

These `config` keys choose the model. The run files in `runs/` show each one in use.

| Key | Options |
|---|---|
| `network`, `atom_list` | any [vulcan3 network](vulcan3.md#the-networks) and its elements |
| `vulcan_cfg_name` | the [vulcan3 config](vulcan3_config.md) the chemistry starts from: a planet name or a path |
| `molecules` | the absorbers of the spectrum |
| `cloud_model` | `powerlaw`, a power-law opacity; `deck`, a grey cloud deck below a fitted pressure; `none` |
| `tp_deep_param` | the deep temperature parameter: `Tint`, or `T1bar`, the temperature at `tp_deep_p_bar` |
| `infer_s_o` | fit S/O as well as the metallicity and C/O |
| `infer_lnM` | fit the planet mass, with a Gaussian prior |
| `infer_offsets` | fit an offset between instruments |
| `infer_noise_inflation`, `noise_inflation_per_group` | fit one noise factor, or one for each instrument |
| `integrate_nuisance` | integrate the offsets and noise factors out of the likelihood |
| `generate_synthetic_data` | fit simulated data made at the `truth_*` values, to test the recovery |

Every parameter that is fitted needs its prior, a `prior_*` key. A run file that leaves one out, or sets a key its
model does not read, is refused when it is loaded.

## The cases

| Folder | What it is |
|---|---|
| `runs/w39b_smc_retrieval/` | the WASP-39b fit, and `smoke.yaml`, the small case of the tutorials |
| `runs/survey/` | one run file for each planet of a sulfur survey: HD 189733b, HD 209458b, WASP-39b, WASP-107b, WASP-166b and WASP-96b |
