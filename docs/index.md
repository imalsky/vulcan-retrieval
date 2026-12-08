# vulcan-retrieval

vulcan-retrieval enables: 1) the photochemistry of an exoplanet atmosphere with VULCAN 3.0, on a CPU or a GPU, 2) the
transmission spectrum of that atmosphere with ExoJAX, 3) derivatives of both with automatic differentiation, and 4)
fits to observed spectra with the photochemistry solved for every model atmosphere.

```{image} _static/example/wasp39b_v5_front.png
:width: 100%
:alt: Three panels for WASP-39b. Left, transit depth against wavelength, the JWST data and one model drawn from the fit. Middle, the fitted temperature against pressure. Right, the fitted C/O against metallicity.
```

## Major features

- [Photochemistry of a hot Jupiter](tutorials/01_photochemistry.md)
- [The transmission spectrum of a model atmosphere](tutorials/02_forward_spectrum.md)
- [The response of the chemistry to metallicity, mixing and temperature](tutorials/03_gradients.md)
- [A fit to a spectrum](tutorials/04_run_spec.md)
- [Hundreds of atmospheres at once on a GPU](gpu.md)
- [The JWST spectrum of WASP-39b, fitted](example.md)

## Resources

- [Install](install.md)
- [Tutorials](tutorials/index.md)
- [Method](method_summary.md)
- [The code](code.md)
- [Citations](citing.md)

```{toctree}
:hidden:
:maxdepth: 2

install
method_summary
code
tutorials/index
gpu
autodiff
example
Citations <citing>
```
