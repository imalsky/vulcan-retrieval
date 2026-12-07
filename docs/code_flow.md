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

The papers behind each package are on the [citations page](citing.md).
