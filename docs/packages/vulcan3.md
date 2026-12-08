# vulcan3

vulcan3 is the package of VULCAN 3.0 ([GitHub](https://github.com/imalsky/VULCAN3)). It solves the photochemistry of
a one-dimensional atmosphere and works on its own, without the other two packages. It installs with the data files it
needs to run: the reaction networks, the thermodynamic data, the photolysis cross sections and the planets below.

Run a planet from the command line by its name or by the path of a config file:

```bash
vulcan3 -c HD189
vulcan3 -c my_planet.yaml
```

A run writes a `.vul` file, which VULCAN 2.0's plotting scripts read. [Tutorial 1](../tutorials/01_photochemistry.md)
runs a planet from Python. The [config file](vulcan3_config.md) page explains the keys of a config file.

## The planets

| Config | Planet | Network |
|---|---|---|
| `HD189` | HD 189733b, the VULCAN 2.0 comparison case | `NCHO_photo_network.txt` |
| `HD189_vulcan3` | HD 189733b with the numerics of upstream VULCAN 3 | `NCHO_photo_network.txt` |
| `HD209` | HD 209458b | `NCHO_photo_network.txt` |
| `W39b` | WASP-39b, 10 times solar metallicity | `SNCHO_photo_network_2025.txt` |
| `Jupiter` | Jupiter, VULCAN 2.0's example | `NCHO_photo_network_lowT_Jupiter.txt` |
| `Earth` | Earth, VULCAN 2.0's example, with O<sub>2</sub> fixed at 0.2 at the surface | `SNCHO_full_photo_network.txt` |
| `K2-18b` | K2-18b at 100 times solar metallicity, with a water cloud | `SNCHO_DMS_photo_network_2025.txt` |

`default` is the same run as `HD189`. Each of these configs lists only the keys that differ from `default`.

## The networks

A network is a text file of reactions with their rate coefficients. Choose one with the `network` key, and list its elements in `atom_list`.

| Network | Elements | Species | Use |
|---|---|---|---|
| `NCHO_photo_network.txt` | H, O, C, N | 69 | the default |
| `NCHO_full_photo_network.txt` | H, O, C, N | 74 | adds O<sub>3</sub>, NO<sub>3</sub>, HNO<sub>3</sub>, N<sub>2</sub>O<sub>5</sub> and CH<sub>3</sub>O<sub>2</sub>, for oxidizing atmospheres |
| `NCHO_thermo_network.txt` | H, O, C, N | 69 | no photochemistry |
| `NCHO_photo_network_lowT_Jupiter.txt` | H, O, C, N | 71 | cold atmospheres; Jupiter |
| `CHO_photo_network.txt` | H, O, C | 41 | no nitrogen |
| `CHO_photo_network_lowT.txt` | H, O, C | 38 | cold atmospheres |
| `SNCHO_photo_network_2025.txt` | H, O, C, N, S | 93 | the default with sulfur |
| `SNCHO_full_photo_network.txt` | H, O, C, N, S | 99 | Earth |
| `SNCHO_DMS_photo_network_2025.txt` | H, O, C, N, S | 101 | adds dimethyl sulfide (CH<sub>3</sub>SCH<sub>3</sub>); K2-18b |
| `SNCHO_DMS_photo_network_Tsai2024.txt` | H, O, C, N, S | 97 | an earlier dimethyl sulfide network |
| `SNCHO_photo_network_C3.txt` | H, O, C, N, S | 93 | adds C<sub>3</sub>, C<sub>3</sub>H, C<sub>4</sub> and C<sub>4</sub>H |
| `SNCHO_photo_network.txt` | H, O, C, N, S | 89 | superseded by the 2025 file |
| `TiSNCHO_photo_network.txt` | H, O, C, N, S, Ti, V | 96 | adds TiO and VO chemistry |

The species are counted from each file by the package's own parser.

## More detail

vulcan3's own documentation is in its repository: the
[method](https://github.com/imalsky/VULCAN3/blob/main/docs/method.md), the
[API](https://github.com/imalsky/VULCAN3/blob/main/docs/api.md) and the
[settings](https://github.com/imalsky/VULCAN3/blob/main/docs/settings.md).
