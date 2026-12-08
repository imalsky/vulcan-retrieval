---
file_format: mystnb
kernelspec:
  name: python3
---

# 3. How the chemistry responds

vulcan3 can return derivatives with its solution. A derivative says how much each abundance changes when a parameter
changes. This page computes the response of the test atmosphere to metallicity, mixing strength and irradiation
temperature, in one solve.

The sampler does not use derivatives. They show which parameter controls which molecule, and where.

Forward mode, used here, carries one input through the solve to every output. Reverse mode traces one output back to
every reaction rate. The [automatic differentiation](../autodiff.md) page explains both.

```{include} ../_fragments/ad_modes.md
```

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
os.chdir("../..")

from retrieval_framework import run_setup

spec = run_setup.load_spec("runs/w39b_smc_retrieval/smoke.yaml")
run_setup.export_runtime(spec.runtime)

from retrieval_framework import pipeline
from retrieval_framework.forward import config as _config  # noqa: F401  # tells the forward model where the data is

pipe = pipeline.build_pipeline(spec.cfg)
chem = pipe.fwd.chem
```

## Solve with derivatives

```{code-cell} ipython3
theta = np.asarray(pipe.theta_truth[: pipe.n_chem_tp], np.float64)  # the chemistry and temperature parameters
steps = {"lnZ": 0.01, "lnKzz": 0.01, "Tirr": 10.0}  # 1% in metallicity, 1% in mixing, 10 K in temperature
direction = np.zeros((len(steps), theta.size))
for k, (name, h) in enumerate(steps.items()):
    direction[k, pipe.names.index(name)] = h

y, dy, diag = chem.converged_y_jvp(theta, direction)
assert bool(diag.conv_normal), "the atmosphere or a derivative did not reach a steady state"
```

## The response

```{code-cell} ipython3
species = ["CO", "H2O", "CH4", "CO2"]
cols = [chem.sidx[sp] for sp in species]
y, dy, p_bar = np.asarray(y), np.asarray(dy), np.asarray(chem.p_bar)
keep = (y[:, cols] > 0).all(axis=1)  # CO2 is exactly zero in the top layer, where a log derivative has no meaning
y, dy, p_bar = y[keep], dy[:, keep], p_bar[keep]
# a mixing ratio is x = n / sum(n), so d ln x = dn / n - d sum(n) / sum(n)
dlnx = dy[:, :, cols] / y[:, cols] - (dy.sum(axis=2) / y.sum(axis=1))[:, :, None]
labels = {"lnZ": r"$\partial \ln x / \partial \ln Z$",
          "lnKzz": r"$\partial \ln x / \partial \ln K_{zz}$",
          "Tirr": r"$\partial \ln x / \partial T_\mathrm{irr}$ (K$^{-1}$)"}

fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True, layout="constrained")
for ax, (k, (name, h)) in zip(axes, enumerate(steps.items()), strict=True):
    for j, sp in enumerate(species):
        ax.plot(dlnx[k, :, j] / h, p_bar, label=sp)
    ax.set_yscale("log")
    ax.set_ylim(p_bar.max(), p_bar.min())
    ax.set_xlabel(labels[name])
    ax.set_box_aspect(1)
axes[0].set_ylabel("pressure (bar)")
axes[0].legend(loc="lower left")
plt.show()
```

In the left and middle panels, each curve is the percent change of a molecule for a 1% change of the parameter. The
right panel gives the fractional change for each kelvin, so -0.04 is -4% per kelvin. Deeper
than about $10^{-6}$ bar, CO and H2O follow the metallicity one to one and CO2 follows it about twice as fast. CH4 responds
most to mixing and to temperature. Higher up, every response is large and changes sign.

[Tutorial 4](04_run_spec.md) fits a spectrum.
