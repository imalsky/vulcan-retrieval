# vulcan-retrieval

vulcan-retrieval fits the transmission spectrum of an exoplanet. It solves the photochemistry for every model
atmosphere: no chemical equilibrium, no precomputed grid and no emulator.

```{image} _static/example/wasp39b_v5_front.png
:width: 100%
:alt: Three panels for WASP-39b. Left, transit depth against wavelength, the JWST data and one model drawn from the fit. Middle, the fitted temperature against pressure. Right, the fitted metallicity against C/O.
```

## Major features

- [Photochemistry of a hot Jupiter](tutorials/01_photochemistry.md)
- [The transmission spectrum of a model atmosphere](tutorials/02_forward_spectrum.md)
- [The response of the chemistry to metallicity, mixing and temperature](tutorials/03_gradients.md)
- [A fit to a spectrum](tutorials/04_run_spec.md)
- [The JWST spectrum of WASP-39b, fitted](example.md)

## Resources

- [Install](install.md)
- [Tutorials](tutorials/index.md)
- [Method](method_summary.md)
- [Code flow](code_flow.md)
- [Citations](citing.md)

```{toctree}
:hidden:
:maxdepth: 2

install
tutorials/index
example
method_summary
code_flow
Citations <citing>
```
