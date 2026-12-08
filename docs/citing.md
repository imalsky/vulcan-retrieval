# Citations and how to cite

## How to cite the code

Cite this repository and the papers of the parts your work used. Each repository has a `CITATION.cff` file, and
GitHub shows it as "Cite this repository". Also state the commit of each repository, the reaction network and the
run file, so that others can repeat the fit.

## What the code is built on

- **Photochemistry.** vulcan3 is VULCAN 3.0 (Malsky et al., in prep.), the JAX version of VULCAN:
  [Tsai et al. 2017](https://doi.org/10.3847/1538-4365/228/2/20) and
  [Tsai et al. 2021](https://doi.org/10.3847/1538-4357/ac29bc).
- **Equilibrium start.** [ExoGibbs](https://github.com/HajimeKawahara/exogibbs) gives the chemical equilibrium that
  each cold solve starts from.
- **Solar abundances.** Metallicity is quoted against
  [Lodders 2020](https://doi.org/10.1093/acrefore/9780190647926.013.145).
- **Spectrum.** ExoJAX: [Kawahara et al. 2022](https://arxiv.org/abs/2105.14782) and
  [Kawahara et al. 2025](https://arxiv.org/abs/2410.06900).
- **Opacities.** The ExoMolOP correlated-k tables:
  [Chubb et al. 2021](https://doi.org/10.1051/0004-6361/202038350). The H2-H2 and H2-He continuum files are from
  the [HITRAN CIA page](https://hitran.org/cia/).
- **Temperature profile.** [Guillot 2010](https://doi.org/10.1051/0004-6361/200913396).
- **Sampler.** nautilus: [Lange 2023](https://doi.org/10.1093/mnras/stad2441).

## Also cited on these pages

- Blondel et al. 2022, Efficient and Modular Implicit Differentiation, NeurIPS.
- [Heng et al. 2018](https://doi.org/10.3847/1538-4365/aad199) and
  [Malik et al. 2019](https://doi.org/10.3847/1538-3881/ab1084): the two-stream actinic flux.
- LeVeque 2002, Finite Volume Methods for Hyperbolic Problems, Cambridge University Press.
- [Moses et al. 2011](https://doi.org/10.1088/0004-637X/737/1/15),
  [Moses et al. 2013](https://doi.org/10.1088/0004-637X/763/1/25) and
  [Moses 2014](https://doi.org/10.1098/rsta.2013.0073).
- Thomas 1949, Elliptic Problems in Linear Difference Equations over a Network, Watson Scientific Computing
  Laboratory, Columbia University.
- [Tsai et al. 2023](https://doi.org/10.1038/s41586-023-05902-2): photochemical SO<sub>2</sub> in WASP-39b.
- [Verwer et al. 1999](https://doi.org/10.1137/S1064827597326651): the second-order Rosenbrock method.
- [Wogan et al. 2025](https://doi.org/10.3847/PSJ/ae0e1c): photochem.

## The data in the example

The WASP-39b spectrum is from [Carter & May et al. 2024](https://doi.org/10.1038/s41550-024-02292-x).
