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

<figure class="ad-modes">
<svg viewBox="0 0 760 330" role="img" aria-label="Forward mode: one input, the metallicity, passes through the converged model to every output. Reverse mode: one output, SO2, is traced back through the converged model to every reaction rate.">
<defs>
<marker id="ad-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="ad-accent-fill"/></marker>
</defs>
<text x="180" y="26" text-anchor="middle" class="ad-title">Forward mode (jvp)</text>
<text x="180" y="46" text-anchor="middle" class="ad-sub">one input → every output, in one pass</text>
<text x="570" y="26" text-anchor="middle" class="ad-title">Reverse mode (vjp)</text>
<text x="570" y="46" text-anchor="middle" class="ad-sub">one output → every input, in one solve</text>
<line x1="380" y1="20" x2="380" y2="310" class="ad-rule"/>
<circle cx="40" cy="170" r="22" class="ad-node ad-hot"/>
<text x="40" y="175" text-anchor="middle" class="ad-label">ln Z</text>
<text x="40" y="214" text-anchor="middle" class="ad-sub">metallicity</text>
<line x1="64" y1="170" x2="118" y2="170" class="ad-flow" marker-end="url(#ad-arrow)"/>
<rect x="122" y="130" width="116" height="80" rx="8" class="ad-box"/>
<text x="180" y="166" text-anchor="middle" class="ad-label">converged</text>
<text x="180" y="186" text-anchor="middle" class="ad-label">model</text>
<line x1="240" y1="170" x2="284" y2="84" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="240" y1="170" x2="284" y2="127" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="240" y1="170" x2="284" y2="170" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="240" y1="170" x2="284" y2="213" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="240" y1="170" x2="284" y2="256" class="ad-flow" marker-end="url(#ad-arrow)"/>
<circle cx="300" cy="84" r="13" class="ad-node ad-hot"/>
<circle cx="300" cy="127" r="13" class="ad-node ad-hot"/>
<circle cx="300" cy="170" r="13" class="ad-node ad-hot"/>
<circle cx="300" cy="213" r="13" class="ad-node ad-hot"/>
<circle cx="300" cy="256" r="13" class="ad-node ad-hot"/>
<text x="320" y="88" class="ad-small">H₂O</text>
<text x="320" y="131" class="ad-small">CO₂</text>
<text x="320" y="174" class="ad-small">SO₂</text>
<text x="320" y="217" class="ad-small">…</text>
<text x="320" y="260" class="ad-small">spectrum</text>
<text x="180" y="300" text-anchor="middle" class="ad-sub">∂(every abundance, every wavelength) / ∂ ln Z</text>
<circle cx="440" cy="84" r="13" class="ad-node ad-hot"/>
<circle cx="440" cy="127" r="13" class="ad-node ad-hot"/>
<circle cx="440" cy="170" r="13" class="ad-node ad-hot"/>
<circle cx="440" cy="213" r="13" class="ad-node ad-hot"/>
<circle cx="440" cy="256" r="13" class="ad-node ad-hot"/>
<text x="418" y="88" text-anchor="end" class="ad-small">k₁</text>
<text x="418" y="131" text-anchor="end" class="ad-small">k₂</text>
<text x="418" y="174" text-anchor="end" class="ad-small">k₃</text>
<text x="418" y="217" text-anchor="end" class="ad-small">…</text>
<text x="418" y="260" text-anchor="end" class="ad-small">kₙ</text>
<line x1="510" y1="170" x2="456" y2="84" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="510" y1="170" x2="456" y2="127" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="510" y1="170" x2="456" y2="170" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="510" y1="170" x2="456" y2="213" class="ad-flow" marker-end="url(#ad-arrow)"/>
<line x1="510" y1="170" x2="456" y2="256" class="ad-flow" marker-end="url(#ad-arrow)"/>
<rect x="512" y="130" width="116" height="80" rx="8" class="ad-box"/>
<text x="570" y="166" text-anchor="middle" class="ad-label">converged</text>
<text x="570" y="186" text-anchor="middle" class="ad-label">model</text>
<line x1="684" y1="170" x2="632" y2="170" class="ad-flow" marker-end="url(#ad-arrow)"/>
<circle cx="708" cy="170" r="22" class="ad-node ad-hot"/>
<text x="708" y="175" text-anchor="middle" class="ad-label">SO₂</text>
<text x="708" y="214" text-anchor="middle" class="ad-sub">one output</text>
<text x="570" y="300" text-anchor="middle" class="ad-sub">∂ SO₂ / ∂(every reaction rate)</text>
</svg>
</figure>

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
