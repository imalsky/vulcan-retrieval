# Automatic differentiation

The text on this page is from the VULCAN 3.0 paper (Malsky et al., in prep.).

## Gradients without finite differences

To recover gradients from a traditional code, one must perturb a parameter, rerun the model, and determine the
difference in results. This costs a full forward model simulation per parameter. Additionally, one must guess at an
appropriate perturbation size.

A direct benefit of building VULCAN 3.0 from pure functions in JAX is that the JAX-native numerical kernels are
differentiable. Through automatic differentiation (AD), VULCAN 3.0 can return gradients of scalar model outputs with
respect to differentiable model inputs. Automatic differentiation computes the derivative of the implemented numerical
model to near floating-point precision. Every elementary operation has a known derivative, and the full model is a long
composition of these operations. Automatic differentiation applies the chain rule throughout the simulation's internal
calculations, so a single forward-mode AD pass returns the derivatives of all outputs with respect to one input at a
cost comparable to a single forward evaluation.

## Forward and reverse mode

The two AD modes (forward- and reverse-) are complementary. Reverse-mode (`jax.grad`/`vjp`) returns the sensitivity of
one scalar output to many inputs at once: for example, how a single quantity like SO<sub>2</sub> depends on every
individual forward and reverse reaction rate. In contrast, forward-mode (`jvp`/`jacfwd`) returns the sensitivity of
many outputs to one input: for example, how a change in metallicity shifts the steady-state abundances of every
species. Forward-mode is cheaper when there are few inputs and many outputs, and reverse-mode is cheaper when there
are many inputs and few outputs.

```{include} _fragments/ad_modes.md
```

## The steady state

Scientifically, we only care about the converged steady state, and not the intermediate path. VULCAN 3.0 integrates
$\partial y/\partial t = f(y,\theta)$ until the composition stops changing, where $y$ is the atmospheric state,
$\theta$ is the set of model parameters we differentiate with respect to, and $f$ is the right-hand side that evolves
$y$ in time. At the steady state $y_\star$ the right-hand side vanishes, $f(y_\star,\theta)=0$. Differentiating this
condition with respect to $\theta$ and applying the implicit function theorem (Blondel et al. 2022) gives the
sensitivity of the steady state with respect to changes in model parameters,

$$
\frac{\partial y_\star}{\partial\theta} = -\left(\frac{\partial f}{\partial y}\right)^{-1}\frac{\partial f}{\partial\theta}.
$$

For inputs that conserve the elemental totals (such as the rate constants), the steady-state gradient depends only on
derivatives of the right-hand side at convergence. It is independent of the many time steps taken to reach it.

We can differentiate with respect to the rate constants, the eddy-diffusion ($K_{zz}$) profile, the boundary fluxes,
and the initial abundances (e.g., metallicity). The temperature profile is differentiable too, except through the
photolysis cross sections. Some inputs cannot be differentiated through, including the photolysis cross sections and
the stellar flux. Condensation in VULCAN 3.0 does not work with AD.

Reverse-mode is currently more limited. We can compute reverse-mode gradients only at the converged steady state,
because the time-stepping loop can be differentiated in forward-mode but not in reverse-mode.

## Examples

**Metallicity sensitivity.** SO<sub>2</sub> is created by oxidizing sulfur with OH (S → SO → SO<sub>2</sub>). A higher
metallicity provides more sulfur and more OH. Therefore, SO<sub>2</sub> rises significantly faster than the elemental
S and O scaling. Forward-mode AD can return the metallicity dependence for every species in a single pass. On
WASP-39b, the SO<sub>2</sub> column abundance has the steepest dependence of those shown, with
$\partial\ln\mathrm{SO}_2/\partial\ln Z=2.6$ for the 10×-solar model used here.

```{figure} _static/paper/metallicity_sensitivity.png
:width: 480px
:alt: Bar chart of the metallicity sensitivity of each species' column abundance

Forward-mode AD through the entire converged model: how fast each major species' column-integrated abundance grows
with metallicity for a simulation of WASP-39b.
```

**Differentiable spectra.** Because the model steps are differentiable, it can be coupled to a differentiable
radiative-transfer code to create a simulated observable spectrum. We chain the converged chemistry into ExoJAX
(Kawahara et al. 2022) and, with one forward-mode `jvp`, obtain the forward-mode derivative of the WASP-39b transit
depth with respect to metallicity at every wavelength.

```{figure} _static/paper/spectrum_sensitivity.png
:width: 560px
:alt: Transit depth against wavelength, coloured by its derivative with respect to metallicity

The WASP-39b spectrum, coloured at each wavelength by $\partial d/\partial\ln Z$, the sensitivity of the transit depth
to metallicity. The largest response is in the SO<sub>2</sub> band near 4 μm.
```

[Tutorial 3](tutorials/03_gradients.md) computes such derivatives for the test atmosphere of the tutorials. The sampler
of vulcan-retrieval does not use derivatives.
