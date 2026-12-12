# 4. Fit a spectrum

One file describes a fit. It holds the planet, the data, the molecules, the priors and the sampler settings. Two
parts of [the file](https://github.com/imalsky/vulcan-retrieval/blob/main/runs/w39b_smc_retrieval/smoke.yaml) of the
test case from tutorials 2 and 3 follow.

The first part sets the planet, the vulcan3 config (which holds the reaction network and the number of layers), the
cloud model and the molecules in the spectrum.

```{literalinclude} ../../runs/w39b_smc_retrieval/smoke.yaml
:language: yaml
:start-at: "  vulcan_cfg_name"
:end-at: "  molecules"
:dedent: 2
```

The second part sets the priors, each as a lower and an upper edge. `baseline_metallicity_solar` is not a prior. It
is the starting metallicity of the planet.

```{literalinclude} ../../runs/w39b_smc_retrieval/smoke.yaml
:language: yaml
:start-at: "  prior_lnZ"
:end-at: "  prior_cloud_alpha"
:dedent: 2
```

`lnZ`, `c_o` and `lnKzz` are the natural logs of the metallicity, the C/O ratio and the mixing strength, each relative
to the planet's starting value. `Tirr` is the irradiation temperature in kelvin.

## Run it

From the repository root:

```bash
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/smoke.yaml --dry-run
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/smoke.yaml
python -m retrieval_framework.nautilus_report output/w39b_smc_retrieval/smoke_nautilus
```

The first line checks the file and prints the model that it describes. The second line samples the posterior. Add
`--resume` to continue a stopped run. The third line writes three figures, which are the fitted spectrum, the
temperature profile and the corner plot. The [WASP-39b example](../example.md) shows them.

The run also writes a record, `nautilus_certificate.json`, and the third line writes it again. The record holds the
settings, the fraction of the model atmospheres that were rejected, and the caveats of the run. It also holds the
quality of the fit when the offsets and noise factors are integrated out. Read it before you quote a number.

## Your own planet

A planet needs three inputs:

- **The observed spectrum.** CSV files with one row for each wavelength bin. The columns are an index, then `wave`,
  `wave_low`, `wave_hig` (μm), `rp/rs`, `rp/rs_err_low` and `rp/rs_err_hih`.
- **The planet and its star**, in a [vulcan3 config file](../code.md#the-vulcan3-config-file). It holds the radius,
  mass and orbit, the stellar radius and UV spectrum, and a starting temperature and mixing profile.
- **Opacity tables** for each molecule in the fit.

Copy one planet's `runs/survey/<planet>_all.yaml` and change the planet's values. `data/survey/` holds the inputs of
those planets, and `data/cm24_wasp39b/` holds the spectra of WASP-39b. The code refuses a file
that leaves out a required value, and the error names the value.

The [method page](../method_summary.md) describes the model, the likelihood and the sampler.
