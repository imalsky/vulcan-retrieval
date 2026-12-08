---
file_format: mystnb
kernelspec:
  name: python3
---

# 2. From an atmosphere to a spectrum

This page computes the transmission spectrum of a model atmosphere. A fit compares this model with the data. vulcan3
solves the chemistry at a given metallicity, C/O, mixing strength and temperature profile. ExoJAX then computes the
transit depth of that atmosphere at each wavelength.

The atmosphere is the test case of the tutorials. It is a reduced model of WASP-39b, with 30 layers instead of 100
and a simpler temperature profile, so that it solves quickly on a laptop. The spectrum covers 2.9 to 5.2 μm, inside
the range of JWST's NIRSpec G395H, with the twelve molecules of the WASP-39b fit.

```{code-cell} ipython3
:tags: [remove-cell]

%config InlineBackend.figure_formats = ["svg"]
```

```{code-cell} ipython3
:tags: [remove-output]

import os

import matplotlib.pyplot as plt
import numpy as np

plt.style.use("tutorial.mplstyle")
os.chdir("../..")  # the repository root: the paths in a run file start there

import dataclasses

from retrieval_framework import config_schema, run_setup

spec = run_setup.load_spec("runs/w39b_smc_retrieval/smoke.yaml")
run_setup.export_runtime(spec.runtime)  # before jax or vulcan3 is imported

# The test case over 2.9-5.2 um, with the molecules of the WASP-39b fit
wasp39 = run_setup.load_spec("runs/w39b_smc_retrieval/wasp39_test1.yaml").cfg
cfg = dataclasses.replace(spec.cfg, nu_min=1.0e4 / 5.2, nu_max=1.0e4 / 2.9, molecules=wasp39.molecules)
config_schema.validate_config(cfg)

from retrieval_framework import pipeline
from retrieval_framework.forward import config as _config  # noqa: F401  # tells the forward model where the data is

pipe = pipeline.build_pipeline(cfg)
```

## Simulate an observation

Make fake data to fit. The test case's run file gives a true value for each parameter. The code solves the chemistry
at those values, computes the spectrum, averages it over the data bins and adds random noise.

```{code-cell} ipython3
obs = pipeline.generate_observations(pipe, seed=cfg.seed)
print("molecules:", ", ".join(cfg.molecules))
print("parameters:", ", ".join(pipe.names))
print("data points:", obs["depth"].size)
```

## Change the metallicity

This step solves three atmospheres side by side, at one third, one and three times the metallicity of the test case.

```{code-cell} ipython3
theta = np.repeat(np.asarray(pipe.theta_truth)[None], 3, axis=0)
theta[:, pipe.names.index("lnZ")] += np.log([1 / 3, 1.0, 3.0])

Y, mu, ok = pipe.solve_cold(theta)
assert np.all(ok), "an atmosphere did not reach a steady state"
```

```{code-cell} ipython3
fwd = pipe.fwd
wl = np.asarray(fwd.wl_um)
order = np.argsort(wl)
ppm = 1e6

fig, ax = plt.subplots(figsize=(6, 6))
for y_col, th, factor in zip(Y, theta, ["1/3", "1", "3"], strict=True):
    atmosphere = fwd.aux_from_y(y_col, th[: pipe.n_chem_tp])
    depth = np.asarray(fwd.rt_depth(atmosphere, *pipe.rt_args(th)))
    ax.plot(wl[order], depth[order] * ppm, lw=1.0, label=f"metallicity × {factor}")
ax.errorbar(np.asarray(pipe.obs["wl"]), obs["depth"] * ppm, obs["sigma"] * ppm, fmt="o", ms=3, color="#2b2b2b",
            elinewidth=0.8, capsize=0, label="simulated data")
ax.set_xlim(wl.min(), wl.max())
ax.set_xlabel(r"wavelength ($\mu$m)")
ax.set_ylabel("transit depth (ppm)")
ax.legend(loc="upper left")
plt.show()
```

The transit depth rises with metallicity across the band. The black points are the simulated observation of the
middle atmosphere, at a resolving power of 200 with 120 ppm errors.

```{code-cell} ipython3
chem = pipe.fwd.chem
p_bar = np.asarray(chem.p_bar)
Y = np.asarray(Y)
vmr_co = Y[:, :, chem.sidx["CO"]] / Y.sum(axis=2)

fig, ax = plt.subplots(figsize=(5, 5))
for row, factor in zip(vmr_co, ["1/3", "1", "3"], strict=True):
    ax.plot(row, p_bar, label=f"metallicity × {factor}")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(p_bar.max(), p_bar.min())
ax.set_xlabel("CO volume mixing ratio")
ax.set_ylabel("pressure (bar)")
ax.legend(loc="lower left")
plt.show()
```

CO follows the metallicity through most of the atmosphere.

[Tutorial 3](03_gradients.md) shows how the chemistry responds to each parameter.
