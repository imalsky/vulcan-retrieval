# Example: WASP-39b

The JWST transmission spectrum of the hot Saturn WASP-39b (Carter & May et al. 2024), fitted with the photochemistry
solved for every model atmosphere.

:::{important}
This is a demonstration of the method, not a published result. The run used an older sulfur reaction network (2021, 89
species), which a 2025 network has since replaced.
:::

::::{container} figure-row

```{figure} _static/example/wasp39b_v5_spectrum.png
:alt: Transit depth against wavelength: the JWST data and the fitted model

The data (NIRISS SOSS and NIRSpec G395H, 150 bins from 1.0 to 5.2 μm) and the fitted model, with its 5-95% range.
```

```{figure} _static/example/wasp39b_v5_tp.png
:alt: Pressure against temperature: the median profile and its 5-95% range

The temperature profile.
```

::::

```{figure} _static/example/wasp39b_v5_corner.png
:width: 85%
:alt: Corner plot of the twelve fitted parameters

The twelve fitted parameters.
```

## The model

| | |
|---|---|
| Chemistry | the 2021 S-N-C-H-O network (89 species) with photochemistry, on 100 layers. The step tolerance was 0.05 and the step limit was 5000. Of the draws with a valid temperature profile, 5.3% were rejected, because their chemistry did not reach a steady state within the limit. |
| Fitted | metallicity, C/O, S/O, mixing strength, four temperature-profile parameters (one of them the temperature at 1 bar, where the survey fits the interior temperature), radius, mass, cloud opacity and slope. Two instrument offsets and three noise terms are integrated out. |
| Spectrum | H2O, CO2, CO, CH4, SO2, HCN, C2H2, H2S, NH3, OCS, SH and SO, with the H2 and He continuum, Rayleigh scattering and a power-law cloud |
| Sampler | nautilus, 1000 live points |
| Cost | 167,904 likelihood calls in 21.3 hours on one NVIDIA GH200 GPU |
