# Code flow

```{image} _static/workflow.svg
:width: 100%
:alt: The fit in three stages. Inputs: the spectrum, the planet and star, the reaction network, the opacities. The loop: the sampler draws parameters, vulcan3 solves the chemistry, ExoJAX computes the spectrum, the likelihood compares it with the data. Results: the posterior, the record of the run, the figures.
```

The run file and the input data go in. The sampler then repeats one loop: draw the parameters, solve the
photochemistry, compute the spectrum, and compare it with the data. The posterior, a record of the run and three
figures come out.

## The packages

- [vulcan3](https://github.com/imalsky/VULCAN3) solves the photochemistry.
- [ExoJAX](https://github.com/HajimeKawahara/exojax) computes the spectrum.
- [vulcan-forward](https://github.com/imalsky/vulcan-forward) runs the two as one model.
- [nautilus](https://github.com/johannesulf/nautilus) is the sampler.
- vulcan-retrieval holds the likelihood, the run files and the report.

## What to cite

If you use the code, cite VULCAN
([Tsai et al. 2017](https://doi.org/10.3847/1538-4365/228/2/20),
[2021](https://doi.org/10.3847/1538-4357/ac29bc)), ExoJAX ([Kawahara et al. 2022](https://arxiv.org/abs/2105.14782),
[2025](https://arxiv.org/abs/2410.06900)), the ExoMolOP opacities
([Chubb et al. 2021](https://doi.org/10.1051/0004-6361/202038350)) and nautilus
([Lange 2023](https://doi.org/10.1093/mnras/stad2441)).
