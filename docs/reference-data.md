# Reference data

A plot can show an observed spectrum or an observed light curve beside the models. artistools holds some of these
files in `artistools/data/refspectra` and `artistools/data/lightcurves`.

## Reference spectra

Give the file name of a reference spectrum as a positional argument of `plotspectra`, beside the model paths:

```sh
artistools plotspectra -t 300 mymodel 2003du_20031213_3219_8822_00.txt
```

artistools looks for the file in the working folder first. Then it looks in the reference spectra of the package.
artistools also accepts a compressed file, e.g. with the extension `.zst`, `.gz`, or `.xz`.

A reference spectrum is a text file with two columns or more: the wavelength in Å, then the flux density f_λ. A line
that starts with `#` is a comment. The file `<name>.meta.yml` beside it gives the metadata. The name of the metadata
file has no compression extension, e.g. `spectrum.txt.meta.yml` for `spectrum.txt.zst`. These keys change the plot:

| Key | Effect |
| --- | --- |
| `label` | The label of the spectrum in the legend. |
| `dist_mpc` | The distance in Mpc. The command scales the flux to the distance of the plot. Without `--distmpc`, the plot takes the `dist_mpc` of the first reference spectrum, or 1 Mpc. Without this key, the command takes the flux to be at the distance of the plot, and it gives a warning. |
| `t` | The time of the spectrum in days. `--scaletoreftime` uses it. |
| `z` | The redshift. The command changes the spectrum to the rest frame. Without this key, the command takes z = 0 and gives a warning. |
| `a_v`, `r_v`, `e_bminusv` | The extinction. Two of these keys give the third. The command removes the reddening with the law of Cardelli, Clayton & Mathis (1989, ApJ, 345, 245-256, doi:10.1086/167900). |
| `mask_telluric` | `true` removes the telluric bands at 13500 to 14400 Å and 18000 to 19400 Å. |
| `scale_factor` | A factor for the flux. |
| `f_lambda_columnindex` | The index of the flux column, from 0 for the first column. The default is 1, which is the second column. |

Some metadata files in the package have no data file, because the data is not public. To use such a spectrum, put
the data file and a copy of its metadata file in the working folder. artistools reads the metadata file beside the
data file that it finds.

## Reference light curves

Use `--reflightcurves` to give one or more file names. The format depends on the quantity that you plot.
The examples below use sample values and a model that covers days 270 and 280.

### Bolometric luminosity

Put the time in days in the first column of `bol.txt`. Put the luminosity in erg/s in the second column.
Separate the columns with spaces. A header line is optional, and it must start with `#`.

```text
#time_days luminosity_erg/s
270 4.5e40
280 4.0e40
```

```sh
artistools plotlightcurves mymodel --reflightcurves bol.txt -o bol.pdf
```

To show error bars, add the columns `luminosity_errminus_erg/s` and `luminosity_errplus_erg/s`, and name the
columns in the header line. The values are the sizes of the error bars, and not the limits of the luminosity.

The file `bol.txt.meta.yml` is optional, and its `label` gives the label in the legend. The reader does not apply a
time correction, a redshift, or a distance to a bolometric light curve. Thus give the rest-frame time since the
explosion and the intrinsic luminosity.

### Magnitude in a band

For a band, give the time in days, the magnitude and the band name. Use commas or spaces between columns.
For example, save these apparent magnitudes in `obs.csv`.

```text
time,magnitude,band
270,13,B
280,14,B
```

Save the metadata beside the data in `obs.csv.meta.yml`.

```yaml
label: Example
timecorrection: 0
dist_mpc: 10
```

```sh
artistools plotlightcurves mymodel --band B --magnitude --reflightcurves obs.csv -o band.pdf
```

- For the bands `rs`, `gs`, `is`, and `zs` of `--band`, write `r`, `g`, `i`, and `z` in the file.
- The reader subtracts `timecorrection` from the time in the file. Give zero if the times already use the model origin.
- With a redshift `z`, the reader divides the result by `1 + z`. Give `time_is_rest_frame: true` to skip this division.
- Give the distance in megaparsecs as `dist_mpc` or the distance modulus as `dist_modulus` for apparent magnitudes.
  At 10 megaparsecs, the distance modulus is 30. The absolute magnitudes are −17 and −16
  before any extinction correction.
- If the metadata has no `dist_mpc` and no `dist_modulus`, the reader calculates the distance from a `z` above 0.
  The log gives the distance and the cosmology.
- Give two of the keys `a_v`, `r_v`, and `e_bminusv` to correct the magnitudes for the extinction.
