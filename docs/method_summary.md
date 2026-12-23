# Method

The code fits a transmission spectrum with nested sampling. For each set of parameters the sampler draws, it solves
the photochemistry of the atmosphere and computes the spectrum of the result.

## Code flow

```{image} _static/workflow.svg
:width: 100%
:alt: The fit in three stages. Inputs: the spectrum, the planet and star, the reaction network, the opacities. The loop: the sampler draws parameters, vulcan3 solves the chemistry, ExoJAX computes the spectrum, the likelihood compares it with the data. Results: the posterior, the record of the run, the figures.
```

The run file and the input data go in. The sampler then repeats one loop. It draws the parameters, solves the
photochemistry, computes the spectrum, and compares it with the data. The posterior, a record of the run and three
figures come out.

The code is three packages, each in its own repository. It uses two outside codes, ExoJAX and nautilus.

- [vulcan3](https://github.com/imalsky/VULCAN3) solves the photochemistry. It is the package of VULCAN 3.0.
- [ExoJAX](https://github.com/HajimeKawahara/exojax) computes the spectrum.
- [vulcan-forward](https://github.com/imalsky/vulcan-forward) runs the two as one forward model.
- [nautilus](https://github.com/johannesulf/nautilus) is the sampler.
- [vulcan-retrieval](https://github.com/imalsky/vulcan-retrieval) holds the likelihood, the run files and the report.

[The code](code.md) describes each package, its config file and its settings.

## The chemistry

VULCAN 3.0 is a fast, differentiable 1D photochemical kinetics solver designed for exoplanet atmospheres. It is
VULCAN 2.0 (Tsai et al. 2017, 2021) with its computational core rewritten in JAX. It solves the continuity equation
for the number density $n_i$ of each species $i$,

$$
\frac{\partial n_i}{\partial t} = P_i - L_i - \frac{\partial \Phi_i}{\partial z},
$$

where $P_i$ and $L_i$ are the chemical production and loss rates, and $\Phi_i$ is the vertical flux from eddy and
molecular diffusion. The production includes the break-up of molecules by starlight.

A solve starts from chemical equilibrium, computed with ExoGibbs. The equations are stiff, so the solver uses a
semi-implicit, second-order Rosenbrock method (Verwer et al. 1999). A solve ends when the atmosphere reaches a steady
state, by VULCAN's own convergence test.

## The spectrum

ExoJAX (Kawahara et al. 2022) computes the transit depth of the solved atmosphere, which is hydrostatic with gravity
falling as $1/r^2$. The opacities are the ExoMolOP correlated-k tables (Chubb et al. 2021), with the H2-H2 and H2-He
continuum, H2 and He Rayleigh scattering and the cloud. The spectrum is averaged over each data bin.

## What is fitted

| Group | Parameters |
|---|---|
| Composition | The metallicity, C/O and, if chosen, S/O. Each is a multiple of the planet's starting value. He/H is fixed. |
| Vertical mixing | One factor that scales the planet's eddy-diffusion profile. |
| Temperature | The analytic profile of an irradiated atmosphere (Guillot 2010). Its parameters are the irradiation temperature and the infrared opacity. The ratio of the visible opacity to the infrared opacity, and a deep temperature, are fitted if chosen. |
| Radius and mass | The radius changes the spectrum only. The mass is fitted if chosen and changes the chemistry's gravity and the spectrum, not the temperature profile; its prior is a normal distribution in the mass itself, cut at zero. |
| Cloud | A power-law opacity, a grey deck, a Mie condensate cloud, the power law with the Mie cloud, or none. A patchy cloud fraction is fitted if chosen. |
| Star | If chosen: the covering fraction of heterogeneities for each visit, their temperature and the photosphere's temperature offset. |
| Instruments | An offset between instruments, and a noise factor for each. |

## Rejected draws

A draw gets zero likelihood in three cases.

- Its temperature profile leaves 220 to 2980 K. The opacity data cover 200 to 3000 K, and the code keeps a margin of
  20 K. A profile is never clipped.
- Its chemistry does not reach a steady state. The solve hits the step limit, or it stops before the limit without
  converging.
- Its likelihood is not finite.

The fit therefore uses the stated prior without these regions. A run saves every rejected draw.

## Likelihood and sampler

The likelihood is Gaussian. The errors are independent, or correlated between the bins of a group as the run
file's `obs_correlation` says. The instrument offsets and noise factors can be integrated out, so
the sampler does not carry them.

The sampler is nautilus (Lange 2023), a nested sampler that proposes points with neural networks.

A solve can start from a nearby solved atmosphere instead of from equilibrium. This is faster, but the result then
depends slightly on the order of the draws. When time allows, such a run solves a sample of its posterior again from
equilibrium and reports the difference.

## More detail

The technical reference of [this code](https://github.com/imalsky/vulcan-retrieval/blob/main/docs/method.md) and of
[the forward model](https://github.com/imalsky/vulcan-forward/blob/main/docs/method.md) gives the equations, the
checks, the output files and the full reference list.
