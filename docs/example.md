# Example: WASP-39b

The JWST transmission spectrum of the hot Saturn WASP-39b (Carter & May et al. 2024), fitted with the photochemistry
solved for every model atmosphere.

:::{important}
This is a demonstration of the method, not a published result. The run used an older sulfur reaction network (2021, 89
species), which a 2025 network has since replaced.
:::

```{figure} _static/example/wasp39b_v5_spectrum.png
:width: 560px
:alt: Transit depth against wavelength: the JWST data and the fitted model

The data (NIRISS SOSS and NIRSpec G395H, 150 bins from 1.0 to 5.2 μm) and the fitted model, with its 5-95% range.
```

```{figure} _static/example/wasp39b_v5_tp.png
:width: 480px
:alt: Pressure against temperature: the median profile and its 5-95% range

The temperature profile.
```

```{figure} _static/example/wasp39b_v5_corner.png
:width: 100%
:alt: Corner plot of the twelve fitted parameters

The twelve fitted parameters.
```

## The model

| | |
|---|---|
| Chemistry | the 2021 S-N-C-H-O network (89 species) with photochemistry, 100 layers; each atmosphere solved to a steady state at a relative tolerance of 0.05, with a limit of 5000 steps |
| Fitted | metallicity, C/O, S/O, mixing strength, four temperature-profile parameters, radius, mass, cloud opacity and slope; two instrument offsets and three noise terms are integrated out |
| Spectrum | H2O, CO2, CO, CH4, SO2, HCN, C2H2, H2S, NH3, OCS, SH and SO; H2 and He continuum; Rayleigh scattering; a power-law cloud |
| Sampler | nautilus, 1000 live points |
| Cost | 167,904 likelihood calls in 21.4 hours on one NVIDIA GH200 GPU |

## Limits

These numbers belong to this model. Its limits:

- One analytic temperature profile, with no convection, and one illumination angle (83°) stand for the whole limb.
  Changing the angle, or using two limbs, moves the SO2 band by several times its error.
- The fitted mass and radius change the spectrum only. The chemistry keeps the nominal values.
- The column is closed and He/H is fixed. No condensation. The cloud is a power law, not a physical model.
- No starspots. The errors are treated as independent and Gaussian.
- Thirteen more molecules that the chemistry makes are left out of the spectrum. The largest, OH, changes it by 2.8
  ppm.
- The UV cross sections are the room-temperature ones.
- The fit to the NIRISS data is poor at the quoted errors. A fitted noise term absorbs the misfit.
- The mixing strength sits at the lower edge of its prior.
- Each solve started from a nearby solved atmosphere. Solving 1000 posterior draws again from chemical equilibrium
  confirmed 919 of them, and moved no median by more than 0.075 standard deviations. The posterior is approximate to
  that level.
- Not shown: the prior that remains after model atmospheres outside the temperature range of the opacities, or without
  a steady state, are rejected.
