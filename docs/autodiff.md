# Automatic differentiation

vulcan3 is written in JAX, so it can return derivatives with its solution. A derivative says how much the
steady-state atmosphere, or its spectrum, changes when an input changes. This page describes the two modes, their
calls, and what each can differentiate.

```{include} _fragments/ad_modes.md
```

## Forward mode

Forward mode carries a change in one input through the whole solve. One pass returns the derivative of every
abundance, in every layer, with respect to that input.

Use it for a few inputs, such as the metallicity, C/O, the mixing strength or the temperature parameters. Call it
from the forward model, with the parameters and the directions to differentiate along.

```python
y, dy, diag = chem.converged_y_jvp(theta, direction)
assert bool(diag.conv_normal)  # the atmosphere and every derivative converged
```

Each row of `direction` is a step in the parameters, of the size of a finite-difference step. An example is 0.01 in
ln Z. `dy` is the change of the atmosphere along each direction, so divide it by the step to get the derivative.
[Tutorial 3](tutorials/03_gradients.md) runs this for metallicity, mixing and temperature.

For the derivative of the spectrum, pass `dy` and the same parameter direction through the spectrum model with
`jax.jvp`.

In vulcan3 itself, the call is `OuterLoop.run_jvp`. It integrates the derivative with the solution, in the same
compiled loop. The loop stops when both have converged, or at the step limit.

## Reverse mode

Reverse mode starts from one number, such as the SO<sub>2</sub> abundance at one pressure. It returns the derivative
of that number with respect to every reaction rate in the network. It shows which reactions control a molecule.

Reverse mode works at the converged atmosphere only, and does not run the time steps backward. vulcan3 solves a
linear system at the steady state. By default it solves the system three times and takes the mean.

```python
from vulcan3.steady_state_grad import steady_state_reaction_sensitivity

dL_dlnk = steady_state_reaction_sensitivity(
    loss_fn, y_star, k_arr, atm, net, compo_array=compo, dz=dz, body_dt=float(final.dt)
)
```

`loss_fn` maps the converged abundances to the one number. With photochemistry on, also pass `photo_recompute_k`, so
that the photolysis rates follow the abundances. `final` is the state the runner returned. `body_dt` is required: pass
the run's final time step, `float(final.dt)`, because the steady state depends on the step.

`steady_state_input_sensitivity` does the same for the temperature profile or the eddy-diffusion profile. You give it
a function that rebuilds the atmosphere from the input.

Reverse mode is exact only for inputs that conserve the elements. For the metallicity, or any other input that
changes the element totals, use forward mode. Reverse mode does not run with the `ffi` solver.

## The steady state

Write one step of the solver as $y \rightarrow G(y,\theta)$. The solver steps until the atmosphere $y$ stops
changing, so the steady state $y_\star$ is a fixed point, $y_\star = G(y_\star,\theta)$. The derivative of the
steady state with respect to a parameter $\theta$ then follows from the implicit function theorem,

$$
\frac{\partial y_\star}{\partial\theta} = \left(I - \frac{\partial G}{\partial y}\right)^{-1}\frac{\partial G}{\partial\theta}.
$$

Reverse mode solves the transpose of this system. The matrix is singular along the directions that conserve each
element. Reverse mode removes those directions before it solves, which is why it is exact only for inputs that
conserve the elements. Forward mode does not solve this system. It carries the derivative through the steps of the
solve.

## What can be differentiated

| Input | Forward mode | Reverse mode |
|---|---|---|
| Metallicity, C/O and other starting abundances | yes | no |
| Eddy-diffusion profile | yes | yes. Check it against forward mode first. |
| Temperature profile | yes, except through the photolysis cross sections | yes, except through the photolysis cross sections and the layer geometry. Check it against forward mode first. |
| Reaction rate constants | not tested | yes |
| Boundary fluxes | not tested | no |
| Photolysis cross sections, stellar flux | no | no |

With condensation, a forward-mode derivative is valid only away from the points where a layer starts or stops
condensing. In reverse mode, the reaction sensitivity holds the condensed reservoir fixed, and
`steady_state_input_sensitivity` refuses a condensing atmosphere. Run
`vulcan3.steady_state_grad.audit_adjoint_scope` on the converged run before you use reverse mode. It reports what
reverse mode does not cover.

## Check a derivative

Compare it with a finite difference of two converged solves. In the recorded tests, forward mode agrees with such a
difference to better than 1%. Reverse mode agrees to between 0.3% and 6% without condensation.

The sampler of vulcan-retrieval does not use derivatives.
