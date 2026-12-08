# Method

The code fits a transmission spectrum with nested sampling. For each set of parameters the sampler draws, it solves
the photochemistry of the atmosphere and computes the spectrum of the result.

## Code flow

```{image} _static/workflow.svg
:width: 100%
:alt: The fit in three stages. Inputs: the spectrum, the planet and star, the reaction network, the opacities. The loop: the sampler draws parameters, vulcan3 solves the chemistry, ExoJAX computes the spectrum, the likelihood compares it with the data. Results: the posterior, the record of the run, the figures.
```

The run file and the input data go in. The sampler then repeats one loop: draw the parameters, solve the
photochemistry, compute the spectrum, and compare it with the data. The posterior, a record of the run and three
figures come out.

The code is three packages, each in its own repository, with two outside codes:

- [vulcan3](https://github.com/imalsky/VULCAN3) solves the photochemistry. It is the package of VULCAN 3.0.
- [ExoJAX](https://github.com/HajimeKawahara/exojax) computes the spectrum.
- [vulcan-forward](https://github.com/imalsky/vulcan-forward) runs the two as one forward model.
- [nautilus](https://github.com/johannesulf/nautilus) is the sampler.
- [vulcan-retrieval](https://github.com/imalsky/vulcan-retrieval) holds the likelihood, the run files and the report.

[The code](code.md) page lists the planets, the reaction networks and the settings of each package.

## The chemistry

VULCAN 3.0 is a fast, differentiable 1D photochemical kinetics solver designed for exoplanet atmospheres. It is
VULCAN 2.0 (Tsai et al. 2017, 2021) with its computational core rewritten in JAX. It solves the continuity equation
for the number density $n_i$ of each species $i$,

$$
\frac{\partial n_i}{\partial t} = P_i - L_i - \frac{\partial \Phi_i}{\partial z},
$$

where $P_i$ and $L_i$ are the chemical production and loss rates, and $\Phi_i$ is the vertical flux from eddy and
molecular diffusion. The production includes the break-up of molecules by starlight.

- **Start.** A solve starts from chemical equilibrium, computed with ExoGibbs.
- **Steps.** The equations are stiff, so the solver uses a semi-implicit, second-order Rosenbrock method (Verwer et
  al. 1999).
- **End.** A solve ends when the atmosphere reaches a steady state, by VULCAN's own convergence test.
- **Speed.** On one CPU core VULCAN 3.0 is 4.3 to 7 times faster than VULCAN 2.0. On a GPU it solves hundreds of
  atmospheres side by side ([GPU](gpu.md)).
- **Agreement.** Its mixing ratios differ from VULCAN 2.0's by a median of $3\times10^{-5}$ to $3\times10^{-4}$ on
  the benchmark planets.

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
- **Radius and mass:** these change the spectrum only, not the chemistry. The mass has a Gaussian prior on its logarithm.
- **Cloud:** a power-law opacity, a grey deck, or none.
- **Instruments:** an offset between instruments and a noise factor for each.

## Rejected draws

A draw gets zero likelihood in three cases:

- Its temperature profile leaves 220 to 2980 K, the range of the opacity tables less a 20 K margin. A profile is
  never clipped.
- Its chemistry does not reach a steady state within the step limit.
- Its likelihood is not finite.

The fit therefore uses the stated prior without these regions. A run saves every rejected draw.

## Likelihood and sampler

The likelihood is Gaussian with independent errors. The instrument offsets and noise factors can be integrated out, so
the sampler does not carry them.

The sampler is nautilus (Lange 2023), a nested sampler that proposes points with neural networks.

A solve can start from a nearby solved atmosphere instead of from equilibrium. This is faster, but the result then
depends slightly on the order of the draws. Such a run solves a sample of its posterior again from equilibrium and
reports the difference.

## More detail

The technical reference of [this code](https://github.com/imalsky/vulcan-retrieval/blob/main/docs/method.md) and of
[the forward model](https://github.com/imalsky/vulcan-forward/blob/main/docs/method.md) gives the equations, the
checks, the output files and the full reference list.
