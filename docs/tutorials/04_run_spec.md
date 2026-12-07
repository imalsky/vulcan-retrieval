# 4. Fit a spectrum

One file describes a fit: the planet, the data, the molecules, the priors and the sampler settings. This is the file of
the test case from tutorials 2 and 3:

```{literalinclude} ../../runs/w39b_smc_retrieval/smoke.yaml
:language: yaml
```

## Run it

From the repository root:

```bash
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/smoke.yaml --dry-run
python -m retrieval_framework.run_nautilus runs/w39b_smc_retrieval/smoke.yaml
python -m retrieval_framework.nautilus_report output/w39b_smc_retrieval/smoke_nautilus
```

The first line checks the file and prints the model it describes. The second samples the posterior; add `--resume` to
continue a stopped run. The third writes three figures: the fitted spectrum, the temperature profile and the corner
plot. The [WASP-39b example](../example.md) shows them.

The third line also writes a record of the run, `nautilus_certificate.json`: its settings, how many model atmospheres
were rejected, the quality of the fit and its caveats. Read it before you quote a number.

## Your own planet

A planet needs three inputs:

- **The observed spectrum.** CSV files with one row per wavelength bin: `wave`, `wave_low`, `wave_hig` (μm), `rp/rs`,
  `rp/rs_err_low`, `rp/rs_err_hih`.
- **The planet and its star**, in a vulcan3 configuration: the radius, mass and orbit, the stellar radius and UV
  spectrum, and a starting temperature and mixing profile.
- **Opacity tables** for each molecule in the fit.

Copy `runs/survey/survey_base.yaml` and one of the planet files beside it, and change the planet's values. `data/survey/`
holds the inputs of those planets. A file that leaves out a required value is refused, and the error names it.

The [method page](../method.md) describes the model, the likelihood and the sampler in full.
