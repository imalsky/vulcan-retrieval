# vulcan-forward

vulcan-forward is the forward model ([GitHub](https://github.com/imalsky/vulcan-forward)). It runs the vulcan3
chemistry for a set of atmospheric parameters, then computes the spectrum of the result with ExoJAX (Kawahara et al.
2022). vulcan-retrieval and a JWST observation planning tool both build on it.

## What it computes

- **The chemistry.** The parameters are the metallicity, C/O, the eddy-diffusion strength and the temperature profile.
  vulcan-forward starts each atmosphere from chemical equilibrium, or from a nearby solved atmosphere, and solves it
  to a steady state with vulcan3. It
  solves many atmospheres at once on the [lane queue](../gpu.md#the-lane-queue).
- **The spectrum.** The transit depth, or the thermal emission, of the solved atmosphere. The opacities are the
  ExoMolOP correlated-k tables (Chubb et al. 2021), with the H2-H2 and H2-He collision-induced absorption, H2 and He
  Rayleigh scattering in transmission, and an optional cloud.
- **Derivatives.** Forward-mode derivatives of the chemistry and the spectrum ([automatic differentiation](../autodiff.md)).

## The molecules of a spectrum

A spectrum includes the absorbers its run lists. Each needs its ExoMolOP table in the data folder
([install](../install.md#opacity-data)). A missing table is an error: the model never leaves out an absorber silently.

The molecules that shape a band must be in the list. vulcan-forward refuses a band that overlaps H2O, CO2, CO, CH4 or
NH3 without them, and warns about HCN, H2S, SO2, C2H2, OCS and SO.

## Its data

The opacity files are not part of the package. The `VULCAN_FORWARD_DATA` environment variable names their folder,
which holds `exomolop/` (the k-tables) and `opacity_cache/` (the continuum tables). The
[install page](../install.md#opacity-data) fetches them.

## More detail

The [method](https://github.com/imalsky/vulcan-forward/blob/main/docs/method.md) of vulcan-forward gives its
equations and checks. Its radiative transfer is compared with petitRADTRANS, and its correlated-k reader with ExoJAX
and exo_k.
