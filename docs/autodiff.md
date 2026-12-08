# Automatic differentiation

vulcan3 is written in JAX, so it can return derivatives with its solution: how much the steady-state atmosphere, or
its spectrum, changes when an input changes. No finite differences and no step size to tune. This page says what you
can differentiate and how.

```{include} _fragments/ad_modes.md
```

## Forward mode: one input, every output

Forward mode carries a change in one input through the whole solve. One pass returns the derivative of every
abundance, in every layer, with respect to that input. The cost is about one more solve for each input.

Use it for a few inputs: the metallicity, C/O, the mixing strength or the temperature parameters. From the forward
model, give the parameters and the directions to differentiate along:

```python
y, dy, diag = chem.converged_y_jvp(theta, direction)  # the atmosphere, its derivatives, the convergence record
assert bool(diag.conv_normal)  # the atmosphere and each derivative reached a steady state
```

Each row of `direction` is a step in the parameters, in the units of a finite-difference step, for example 0.01 in
ln Z. [Tutorial 3](tutorials/03_gradients.md) runs this for metallicity, mixing and temperature. The derivative of
the spectrum follows by passing `dy` through ExoJAX with `jax.jvp`.

In vulcan3 itself, the call is `OuterLoop.run_jvp`. The derivative is integrated with the solution, in the same
compiled loop, and the run ends only when both have converged.

## Reverse mode: one output, every input

Reverse mode starts from one number, such as the SO<sub>2</sub> abundance at one pressure, and returns its derivative
with respect to every reaction rate in the network at once. It answers "which reactions control this molecule".

It works at the converged atmosphere only. The time-stepping loop is not run backward. vulcan3 solves one linear
system at the steady state:

```python
from vulcan3.steady_state_grad import steady_state_reaction_sensitivity

dL_dlnk = steady_state_reaction_sensitivity(loss_fn, y_star, k_arr, atm, net, compo_array=compo, dz=dz)
```

`loss_fn` maps the converged abundances to the one number. With photochemistry on, also pass `photo_recompute_k`, so
that the photolysis rates follow the abundances. `steady_state_input_sensitivity` does the same for the temperature
or eddy-diffusion profile. Reverse mode is exact only for inputs that conserve the elements. For the metallicity, the
boundary fluxes or any other input that changes the element totals, use forward mode.

## The steady state

Write one step of the solver as $y \rightarrow G(y,\theta)$. The solver steps until the atmosphere $y$ stops
changing, so the steady state $y_\star$ is a fixed point: $y_\star = G(y_\star,\theta)$. The derivative of the
steady state with respect to a parameter $\theta$ then follows from the implicit function theorem:

$$
\frac{\partial y_\star}{\partial\theta} = \left(I - \frac{\partial G}{\partial y}\right)^{-1}\frac{\partial G}{\partial\theta}.
$$

Reverse mode solves the transpose of this system once for each output. Forward mode carries the derivative through
the steps of the solve.

## What can be differentiated

| Input | Forward mode | Reverse mode |
|---|---|---|
| Reaction rate constants | yes | yes |
| Eddy-diffusion profile | yes | yes; check it against forward mode first |
| Metallicity, C/O and other starting abundances | yes | no |
| Boundary fluxes | yes | no |
| Temperature profile | yes, except through the photolysis cross sections | the same; check it against forward mode first |
| Photolysis cross sections, stellar flux | no | no |

With condensation, a forward-mode derivative is valid only away from the points where a layer starts or stops
condensing. Reverse mode covers condensation in part: run `vulcan3.steady_state_grad.audit_adjoint_scope` on the converged run
first, which reports what it does not cover. Reverse mode does not run with the `ffi` solver.

## Check a derivative

Compare it with a finite difference of two converged solves. In the cases tested, forward mode agrees with such a
difference to better than a few percent, and reverse mode to a few percent.

The sampler of vulcan-retrieval does not use derivatives.
