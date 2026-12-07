---
file_format: mystnb
kernelspec:
  name: python3
---

# 2. From an atmosphere to a spectrum

A fit needs a model that turns atmospheric parameters into the spectrum a telescope would measure. The model has two
steps. vulcan3 solves the chemistry for a given metallicity, C/O, mixing strength and temperature profile. ExoJAX then
computes the transit depth of that atmosphere at each wavelength.

This page uses a small test case: a WASP-39b-like atmosphere, seen in a narrow band near 2.3 μm. CO, H2O, CH4, NH3 and
H2S absorb there, and the model has all five.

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

from retrieval_framework import run_setup

spec = run_setup.load_spec("runs/w39b_smc_retrieval/smoke.yaml")
run_setup.export_runtime(spec.runtime)  # before jax or vulcan3 is imported

from retrieval_framework import pipeline
from retrieval_framework.forward import config as _config  # noqa: F401  # tells the forward model where the data is

pipe = pipeline.build_pipeline(spec.cfg)
```

## Simulate an observation

Solve the atmosphere at known parameters, compute its spectrum and add noise.

```{code-cell} ipython3
obs = pipeline.generate_observations(pipe, seed=spec.cfg.seed)
print("parameters:", ", ".join(pipe.names))
```

## Change the metallicity

Three atmospheres, at one third, one and three times the metallicity of the test case, solved side by side.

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

fig, ax = plt.subplots(figsize=(5, 5))
for y_col, th, factor in zip(Y, theta, ["1/3", "1", "3"], strict=True):
    atmosphere = fwd.aux_from_y(y_col, th[: pipe.n_chem_tp])
    depth = np.asarray(fwd.rt_depth(atmosphere, *pipe.rt_args(th)))
    ax.plot(wl[order], depth[order] * ppm, label=f"metallicity × {factor}")
ax.errorbar(np.asarray(pipe.obs["wl"]), obs["depth"] * ppm, obs["sigma"] * ppm, fmt="o", ms=3.5, color="#2b2b2b",
            elinewidth=0.8, label="simulated data")
ax.set_xlim(wl.min(), wl.max())
ax.set_xlabel(r"wavelength ($\mu$m)")
ax.set_ylabel("transit depth (ppm)")
ax.legend(loc="upper left")
plt.show()
```

The transit depth rises with metallicity across the band. The black points are the simulated observation, in three
wide bins.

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
