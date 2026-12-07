# vulcan-retrieval

Fit the transmission spectrum of an exoplanet with the photochemistry solved for every model atmosphere. No chemical
equilibrium, no precomputed grid and no emulator.

```{image} _static/workflow.svg
:width: 100%
:alt: The fit in three stages. Inputs: the spectrum, the planet and star, the reaction network, the opacities. The loop: the sampler draws parameters, vulcan3 solves the chemistry, ExoJAX computes the spectrum, the likelihood compares it with the data. Results: the posterior, the record of the run, the figures.
```

## An example

```{image} _static/example/wasp39b_v5_spectrum.png
:width: 520px
:alt: WASP-39b transit depth against wavelength: the JWST data and the fitted model
```

The JWST spectrum of WASP-39b, fitted with 12 parameters and 12 molecules on one GPU. See the
[example](example.md).

## Start

[Install](install.md) the code, then follow the [tutorials](tutorials/index.md).

The code builds on [vulcan3](https://github.com/imalsky/VULCAN3),
[vulcan-forward](https://github.com/imalsky/vulcan-forward), [ExoJAX](https://github.com/HajimeKawahara/exojax) and
[nautilus](https://github.com/johannesulf/nautilus). If you use it, cite VULCAN
([Tsai et al. 2017](https://doi.org/10.3847/1538-4365/228/2/20),
[2021](https://doi.org/10.3847/1538-4357/ac29bc)), ExoJAX ([Kawahara et al. 2022](https://arxiv.org/abs/2105.14782),
[2025](https://arxiv.org/abs/2410.06900)), the ExoMolOP opacities
([Chubb et al. 2021](https://doi.org/10.1051/0004-6361/202038350)) and nautilus
([Lange 2023](https://doi.org/10.1093/mnras/stad2441)).

```{toctree}
:hidden:
:maxdepth: 2

install
tutorials/index
example
method_summary
```
