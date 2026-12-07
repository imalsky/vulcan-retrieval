# Method

The code fits a transmission spectrum with nested sampling. For each set of parameters the sampler draws, it solves the
photochemistry of the atmosphere and computes the spectrum of the result.

## What is fitted

- **Composition:** the metallicity, C/O and, if wanted, S/O. Each is a multiple of the planet's starting value. He/H is
  fixed.
- **Vertical mixing:** one factor that scales the planet's eddy-diffusion profile.
- **Temperature:** the analytic profile of an irradiated atmosphere (Guillot 2010). Its parameters are the irradiation
  temperature, the infrared opacity, the visible-to-infrared opacity ratio and a deep temperature.
- **Radius and mass:** these change the spectrum only, not the chemistry. The mass has a Gaussian prior.
- **Cloud:** a power-law opacity, a grey deck, or none.
- **Instruments:** an offset between instruments and a noise factor for each.

## The model atmosphere

**Chemistry.** vulcan3 is a JAX port of VULCAN (Tsai et al. 2017, 2021). It starts from chemical equilibrium at the
drawn temperature and composition. It then follows the reactions, the mixing and the photolysis until the atmosphere
reaches a steady state, by VULCAN's own convergence test.

**Spectrum.** ExoJAX (Kawahara et al. 2022) computes the transit depth of the solved atmosphere, which is hydrostatic
with gravity falling as $1/r^2$. The opacities are the ExoMolOP correlated-k tables (Chubb et al. 2021), with the H2-H2
and H2-He continuum, H2 and He Rayleigh scattering and the cloud. The spectrum is averaged over each data bin.

## Rejected draws

A draw gets zero likelihood in two cases:

- Its temperature profile leaves 220 to 2980 K, the range the opacities cover. A profile is never clipped.
- Its chemistry does not reach a steady state within the step limit.

The fit therefore uses the stated prior without these regions. A run saves every rejected draw.

## Likelihood and sampler

The likelihood is Gaussian with independent errors. The instrument offsets and noise factors can be integrated out, so
the sampler does not carry them.

The sampler is nautilus (Lange 2023), a nested sampler that proposes points with neural networks. On a GPU, hundreds of
atmospheres are solved side by side.

A solve can start from a nearby solved atmosphere instead of from equilibrium. This is faster, but the result then
depends slightly on the order of the draws. Such a run solves a sample of its posterior again from equilibrium and
reports the difference.

## More detail

The technical reference of [this code](https://github.com/imalsky/vulcan-retrieval/blob/main/docs/method.md) and of
[the forward model](https://github.com/imalsky/vulcan-forward/blob/main/docs/method.md) gives the equations, the
checks, the output files and the full reference list.
