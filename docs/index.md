# vulcan-retrieval

Exoplanet atmospheres can be driven out of thermochemical equilibrium by photochemistry and transport-induced
quenching. For example, assuming thermochemical equilibrium, SO<sub>2</sub> would be negligible in WASP-39b's
transmission spectrum; yet JWST detected SO<sub>2</sub>, implying a photochemical origin (Tsai et al. 2023). Running
photochemical codes within retrieval frameworks has been practically computationally prohibitive.

vulcan-retrieval is a retrieval with full photochemistry in the forward model. Every model atmosphere the sampler
draws is solved to a photochemical steady state, and the transit depth of the result is compared with the data. There
is no equilibrium chemistry, no precomputed grid and no emulator.

The chemistry is VULCAN 3.0, a fast, differentiable 1D photochemical kinetics solver designed for exoplanet
atmospheres. The computational core of VULCAN 2.0 (Tsai et al. 2017, 2021) is rewritten as a JIT-compiled,
differentiable JAX program. The new code is substantially faster, with single-CPU benchmark speedups of 4.3-7×, and
also adds several major capabilities: batching, automatic differentiation, and GPU integration. The spectrum is
computed with ExoJAX (Kawahara et al. 2022), and the sampler is nautilus (Lange 2023).

```{image} _static/example/wasp39b_v5_front.png
:width: 100%
:alt: Three panels for WASP-39b. Left, transit depth against wavelength, the JWST data and one model drawn from the fit. Middle, the fitted temperature against pressure. Right, the fitted metallicity against C/O.
```

## Major features

- [Photochemistry of a hot Jupiter](tutorials/01_photochemistry.md)
- [The transmission spectrum of a model atmosphere](tutorials/02_forward_spectrum.md)
- [Hundreds of atmospheres at once on a GPU](gpu.md)
- [Derivatives of the chemistry and the spectrum](autodiff.md)
- [A fit to a spectrum](tutorials/04_run_spec.md)
- [The JWST spectrum of WASP-39b, fitted](example.md)

## Resources

- [Install](install.md)
- [Method](method_summary.md)
- [Tutorials](tutorials/index.md)
- [The packages](packages/index.md)
- [Citations](citing.md)

```{toctree}
:hidden:
:maxdepth: 2

install
method_summary
code_flow
tutorials/index
gpu
autodiff
example
packages/index
Citations <citing>
```
