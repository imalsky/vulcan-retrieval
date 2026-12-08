# Method

The text on this page about the chemistry is from the VULCAN 3.0 paper (Malsky et al., in prep.).

## Why photochemistry

Exoplanet atmospheres can be driven out of thermochemical equilibrium by photochemistry and transport-induced quenching
(Moses et al. 2011, 2013). For an atmosphere in thermochemical equilibrium, the forward and backward rates of all
reactions are in balance. Modeling equilibrium chemistry is straightforward, as chemical abundances can be determined
by minimizing the Gibbs free energy of the system. However, thermochemical-equilibrium assumptions break down where
photochemical or transport timescales become shorter than chemical relaxation timescales, which commonly occurs at
lower temperatures (below ~2000 K; Moses 2014) or in low-pressure upper atmospheres. In these regimes, accurate
atmospheric models require chemical kinetics.

For example, assuming thermochemical equilibrium, SO<sub>2</sub> would be negligible in WASP-39b's transmission
spectrum; yet JWST detected SO<sub>2</sub>, implying a photochemical origin (Tsai et al. 2023).

```{figure} _static/paper/disequilibrium.png
:width: 100%
:alt: Left, planet radius against equilibrium temperature for the confirmed planets. Right, the WASP-39b SO2 mixing ratio in equilibrium and with kinetics.

Left: confirmed planets with a measured radius and equilibrium temperature, the planets with published evidence of
photochemistry or transport-induced quenching, and the solar system planets. Right: the WASP-39b SO<sub>2</sub>
volume mixing ratio in thermochemical equilibrium (dotted) and with full VULCAN 2.0 kinetics (solid). The inputs are
from Tsai et al. (2023).
```

Every exoplanet-atmosphere simulation must balance physical complexity against computational cost. Currently, running
photochemical codes within retrieval frameworks remains practically computationally prohibitive. vulcan-retrieval
makes it practical with VULCAN 3.0, whose computational core is rewritten as a JIT-compiled, differentiable JAX program.

## The chemistry: VULCAN 3.0

Briefly, VULCAN solves the coupled one-dimensional mass-continuity equations that govern the number density $n_i$ of
each species $i$,

$$
\frac{\partial n_i}{\partial t} = P_i - L_i - \frac{\partial \Phi_i}{\partial z},
$$

where $P_i$ and $L_i$ are the chemical production and loss rates of species $i$, $z$ is the vertical coordinate, and
$\Phi_i$ is the vertical transport flux from eddy and molecular diffusion. The transport flux is

$$
\Phi_i = -K_{zz} N \frac{\partial X_i}{\partial z}
  - D_i N \left[ \frac{\partial X_i}{\partial z}
  + X_i \left( \frac{1}{H_i} - \frac{1}{H_0} \right)
  + X_i \frac{\alpha_{T,i}}{T} \frac{\partial T}{\partial z} \right],
$$

where $X_i = n_i/N$ is the volume mixing ratio, $N$ is the total number density, $K_{zz}$ is the eddy diffusion
coefficient, $D_i$ is the molecular diffusion coefficient, $H_i$ and $H_0$ are the species and atmospheric pressure
scale heights, and $\alpha_{T,i}$ is the thermal diffusion factor (Tsai et al. 2021). The vertical transport term is
discretized with the finite volume method (LeVeque 2002). This results in a set of coupled ordinary differential
equations that can be integrated in time.

The resulting system is extremely stiff: Tsai et al. (2017) find that in a C-H-O network the fastest reaction
timescales can be 20-30 orders of magnitude shorter than the slowest. Because of the system's stiffness, an explicit
integrator would need timesteps short enough to resolve the fastest reaction, making the problem prohibitively
expensive. Instead, VULCAN 2.0 and VULCAN 3.0 use a semi-implicit, second-order Rosenbrock method (Verwer et al. 1999).

Conceptually, linearly implicit methods can be thought of as an explicit solver with an added correction term that
helps stability for stiff systems. Explicit (top) and first-order linearly implicit (bottom) methods are

$$
\begin{aligned}
\Delta\mathbf{n} &= \Delta t\,\frac{d\mathbf{n}}{dt}\Big|_{\mathbf{n}(t)} \\
\Delta\mathbf{n} &= \Delta t\Big[\frac{d\mathbf{n}}{dt}\Big|_{\mathbf{n}(t)} + \mathbf{J}\big|_{\mathbf{n}(t)}\,\Delta\mathbf{n}\Big]
\end{aligned}
$$

where $\mathbf{J}$ is the Jacobian: the sensitivity of the rate of change of each species, with respect to the
abundance of every species, in every layer. The timestep, $\Delta t$, is no longer set by the fastest reaction
timescales in the system for numerical stability. This is because the reformatted equations let the rates of change
vary (linearly) with the abundances over the step, rather than holding them constant, so the species relax toward
their steady state values.

Backward rate coefficients are computed from the forward rate coefficients using thermodynamic equilibrium constants.
The initial equilibrium composition state is computed with ExoGibbs (Kawahara 2026), a Gibbs-energy minimizer written
in JAX. For photochemistry, the actinic flux is computed with the same two-stream method (Malik et al. 2019; Heng et
al. 2018) as VULCAN 2.0, including Rayleigh scattering from H<sub>2</sub> and He.

The default C-H-N-O network uses rate coefficients that have mostly been validated for ~300-2500 K. The newer
C-H-N-O-S network adds sulfur chemistry (Tsai et al. 2021, 2023). Low-temperature networks are included for cooler
atmospheres. The [vulcan3 page](packages/vulcan3.md) lists the networks and the planets that ship with the package.

## Speed

By far the most computationally demanding part of the original calculation was solving the ODEs, which accounted for
approximately 90% of the wall-clock time. Most of the speedup comes from three changes:

- **A block-Thomas linear solver** (Thomas 1949). The Jacobian is block-tridiagonal: each layer contributes a dense
  chemistry block to the diagonal, while diffusion adds only diagonal entries to the blocks linking neighboring layers.
  VULCAN 3.0 factorizes the matrix once per step, block by block, and reuses it for both Rosenbrock stages.
- **An analytic Jacobian** built from the reaction stoichiometry, about 10 times faster to evaluate than VULCAN 2.0's.
- **A compiled chemistry right-hand side.** $P_i - L_i$ is turned into JAX code, built directly from the supplied
  reaction network and compiled with the rest of the integration loop.

```{figure} _static/paper/step_cost.png
:width: 100%
:alt: Bar charts of wall-clock time by operation for VULCAN 2.0 and VULCAN 3.0

Wall-clock time for VULCAN 2.0 (left) and VULCAN 3.0 (right), broken down by operation, for one converged HD 189733b
simulation on one CPU core.
```

| Planet | VULCAN 2.0 | photochem | VULCAN 3.0 |
|---|---|---|---|
| HD 189733b | 356 s | 81 s | 67.8 s |
| HD 209458b | 272 s | 60 s | 63.3 s |
| WASP-39b | 1545 s | 965 s | 248.0 s |
| Earth | 2530 s | | 581.5 s |

Wall-clock time for one converged run of each benchmark planet on one core of an Intel Xeon Platinum 8462Y+ (median of
three runs), with the compilation of VULCAN 3.0 included. photochem is the independent code of Wogan et al. (2025),
run with VULCAN 2.0's chemistry.

## Validation

VULCAN 3.0 closely reproduces VULCAN 2.0. Across all species, the median fractional difference in volume mixing ratio
is $1.9\times10^{-4}$ for WASP-39b, $2.6\times10^{-5}$ for HD 189733b, and $2.7\times10^{-4}$ for HD 209458b. Both
VULCAN versions also qualitatively reproduce the photochemical SO<sub>2</sub> production found by photochem.

```{figure} _static/paper/three_codes_w39b.png
:width: 520px
:alt: Mixing ratio against pressure for sulfur and major species from three codes

WASP-39b sulfur species and major C/O species for VULCAN 2.0 (solid), VULCAN 3.0 (dashed), and the independent
photochem code (dotted).
```

## The spectrum

ExoJAX (Kawahara et al. 2022) computes the transit depth of the solved atmosphere, which is hydrostatic with gravity
falling as $1/r^2$. The opacities are the ExoMolOP correlated-k tables (Chubb et al. 2021), with the H2-H2 and H2-He
continuum, H2 and He Rayleigh scattering and the cloud. The spectrum is averaged over each data bin.

## What is fitted

- **Composition:** the metallicity, C/O and, if wanted, S/O. Each is a multiple of the planet's starting value. He/H is
  fixed.
- **Vertical mixing:** one factor that scales the planet's eddy-diffusion profile.
- **Temperature:** the analytic profile of an irradiated atmosphere (Guillot 2010). Its parameters are the irradiation
  temperature, the infrared opacity, the visible-to-infrared opacity ratio and a deep temperature.
- **Radius and mass:** these change the spectrum only, not the chemistry. The mass has a Gaussian prior.
- **Cloud:** a power-law opacity, a grey deck, or none.
- **Instruments:** an offset between instruments and a noise factor for each.

For each set of parameters the sampler draws, the code solves the photochemistry of the atmosphere to a steady state
and computes the spectrum of the result. Each solve starts from chemical equilibrium at the drawn temperature and
composition, and ends on VULCAN's own convergence test.

## Rejected draws

A draw gets zero likelihood in two cases:

- Its temperature profile leaves 220 to 2980 K, the range the opacities cover. A profile is never clipped.
- Its chemistry does not reach a steady state within the step limit.

The fit therefore uses the stated prior without these regions. A run saves every rejected draw.

## Likelihood and sampler

The likelihood is Gaussian with independent errors. The instrument offsets and noise factors can be integrated out, so
the sampler does not carry them.

The sampler is nautilus (Lange 2023), a nested sampler that proposes points with neural networks. On a GPU, hundreds of
atmospheres are solved side by side ([GPU](gpu.md)).

A solve can start from a nearby solved atmosphere instead of from equilibrium. This is faster, but the result then
depends slightly on the order of the draws. Such a run solves a sample of its posterior again from equilibrium and
reports the difference.

## More detail

The technical reference of [this code](https://github.com/imalsky/vulcan-retrieval/blob/main/docs/method.md) and of
[the forward model](https://github.com/imalsky/vulcan-forward/blob/main/docs/method.md) gives the equations, the
checks, the output files and the full reference list.
