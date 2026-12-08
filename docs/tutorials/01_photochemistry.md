---
file_format: mystnb
kernelspec:
  name: python3
---

# 1. Photochemistry of a hot Jupiter

vulcan3 solves the chemistry of a one-dimensional atmosphere. It follows the chemical reactions, the vertical mixing
and the break-up of molecules by starlight until the atmosphere stops changing. It is a JAX port of VULCAN (Tsai et al.
2017, 2021).

This page solves the hot Jupiter HD 189733b, vulcan3's default case. The package ships example configs for five more
planets, from Earth to WASP-39b. [The vulcan3 config file](../code.md#the-vulcan3-config-file) shows how to run
another.

```{code-cell} ipython3
:tags: [remove-cell]

%config InlineBackend.figure_formats = ["svg"]
```

## Set up the atmosphere

The first step loads the config file and builds the starting state. This state holds the atmosphere, the reaction
rates and the starting abundances.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np
import vulcan3

plt.style.use("tutorial.mplstyle")

cfg = vulcan3.make_config(use_print_prog=False)  # the packaged HD 189733b case
rs = vulcan3.RunState.with_pre_loop_setup(cfg)  # the atmosphere, the reaction rates, the starting abundances

from vulcan3 import chem_funs, legacy_io, op_jax, outer_loop

print(f"{chem_funs.ni} species, {chem_funs.nr} reactions, {rs.atm.Tco.shape[0]} layers")
```

## Run the solver

The solver steps the chemistry forward in time until the abundances stop changing. `end_case` is 1 when the
atmosphere passes VULCAN's steady-state test.

```{code-cell} ipython3
solve = outer_loop.OuterLoop(op_jax.Ros2JAX(), legacy_io.Output(cfg=cfg), cfg=cfg)
rs = solve(rs)

assert int(rs.params.end_case) == 1, "the atmosphere did not reach a steady state"
print(f"steady state after {int(rs.params.count)} steps")
```

## The result

```{code-cell} ipython3
species = ["H2O", "CO", "CO2", "CH4", "NH3", "HCN"]
p_bar = np.asarray(rs.atm.pco) / 1e6  # dyn cm^-2 to bar
vmr = np.asarray(rs.step.ymix)

fig, ax = plt.subplots(figsize=(5, 5))
for sp in species:
    ax.plot(vmr[:, chem_funs.spec_list.index(sp)], p_bar, label=sp)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1e-10, 1e-2)
ax.set_ylim(p_bar.max(), p_bar.min())
ax.set_xlabel("volume mixing ratio")
ax.set_ylabel("pressure (bar)")
ax.legend(loc="lower left")
plt.show()
```

CH4 and NH3 stay nearly constant from about 1 bar up to $10^{-3}$ bar, then fall. HCN rises where they fall. The usual
explanation is that mixing carries deep gas upward faster than it can react, and that starlight breaks molecules
apart higher up.

[Tutorial 2](02_forward_spectrum.md) turns an atmosphere like this into a spectrum.
