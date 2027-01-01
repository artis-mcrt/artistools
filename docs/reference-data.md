# Reference data

A plot can show an observed spectrum or an observed light curve beside the models. artistools holds some observed
spectra and two bolometric light curves of AT2017gfo. This command gives the names of the spectra:

```sh
ls "$(artistools getpath)/data/refspectra"
```

The bolometric light curves are in the folder `"$(artistools getpath)/data/lightcurves/bollightcurves"`. For some other
spectra and for the band light curves, artistools holds only the metadata files, because the data is not public.

## Reference spectra

Give the file name of a reference spectrum as a positional argument of `plotspectra`, beside the model paths:

```sh
artistools plotspectra -t 242 mymodel 2003du_20031213_3219_8822_00.txt
```

The time of a model counts from the explosion. The label of this spectrum, `SN2003du +221.3d`, counts from the maximum
in the B band (Stanishev et al. 2007, A&A, 469, 645-661, doi:10.1051/0004-6361:20066020). The maximum was approximately
21 days after the explosion (Tanaka et al. 2011, MNRAS, 410, 1725-1738, doi:10.1111/j.1365-2966.2010.17556.x). Thus the
example gives `-t 242`.

The plot is at the distance of the spectrum, 30.47 Mpc. With `--print-data`, the column `f_lambda.<model>` is the flux
density at 1 Mpc, and `flux_plotted.<model>` is the flux density at 30.47 Mpc.

artistools looks for the file in the working folder first. Then it looks in the reference spectra of the package.
artistools also accepts a compressed file, e.g. with the extension `.zst`, `.gz`, or `.xz`.

A reference spectrum is a text file with two columns or more: the wavelength in Å, then the flux density f_λ. A line
that starts with `#` is a comment. The file `<name>.meta.yml` beside it gives the metadata. The name of the metadata
file has no compression extension, e.g. `spectrum.txt.meta.yml` for `spectrum.txt.zst`. These keys change the plot:

| Key | Effect |
| --- | --- |
| `label` | The label of the spectrum in the legend. |
| `dist_mpc` | The distance in Mpc. The command scales the flux to the distance of the plot. Without `--distmpc`, the plot takes the `dist_mpc` of the first reference spectrum, or 1 Mpc. Without this key, the command takes the flux to be at the distance of the plot, and it gives a warning. |
| `t` | The time of the spectrum in days. The metadata file can count this time from the explosion or from the maximum. `--scaletoreftime` takes a time in days, and it scales the flux from `t` to that time with the decay law of Co56. Count both times from the same origin. The command stops with an error if `t` is 150 days or less. |
| `z` | The redshift. The command changes the spectrum to the rest frame. Without this key, the command takes z = 0 and gives a warning. |
| `a_v`, `r_v`, `e_bminusv` | The extinction. Two of these keys give the third. The command removes the reddening with the law of Cardelli, Clayton & Mathis (1989, "The relationship between infrared, optical, and ultraviolet extinction", ApJ, 345, 245-256, <https://doi.org/10.1086/167900>). |
| `mask_telluric` | `true` removes the telluric bands at 13500 to 14400 Å and 18000 to 19400 Å. |
| `scale_factor` | A factor for the flux. |
| `f_lambda_columnindex` | The index of the flux column, from 0 for the first column. The default is 1, which is the second column. |

For some spectra, artistools holds only the metadata file. To use such a spectrum, put the data file and a copy of the
metadata file in the working folder. artistools reads the metadata file beside the data file that it finds.

## Reference light curves

Give one or more files with `--reflightcurves` of `plotlightcurves`. The format of a file depends on the plot.

### Bolometric luminosity

The first two columns are the time since the explosion in rest-frame days and the luminosity in erg/s, with spaces
between them. The header line is optional, and it must start with `#`. To draw error bars, give the two columns of the
error sizes and a header line with the names in this example:

```text
#time_days luminosity_erg/s luminosity_errminus_erg/s luminosity_errplus_erg/s
270 4.5e40 1e39 2e39
280 4.0e40 1e39 2e39
```

```sh
artistools plotlightcurves mymodel --reflightcurves bol.txt
```

The file `bol.txt.meta.yml` can give the `label` for the legend. The command uses no other key for this plot.

### Band magnitudes

The columns are `time` in days, `magnitude`, and `band`, with commas or spaces between them. The header line is
necessary. For the bands `rs`, `gs`, `is`, and `zs` of `--band`, write `r`, `g`, `i`, and `z` in the file.

```text
time,magnitude,band
58000,13,B
58010,14,B
```

Put the metadata in the file `obs.csv.meta.yml` beside `obs.csv`. Without this file, the command takes the metadata
file of the same name in `data/lightcurves` of the package.

```yaml
label: Example
timecorrection: 57730
dist_mpc: 10
```

```sh
artistools plotlightcurves mymodel --band B --reflightcurves obs.csv
```

| Key | Effect |
| --- | --- |
| `label` | The label in the legend. |
| `timecorrection` | The time of the explosion on the time scale of the file, e.g. an MJD. The command subtracts it from each time. This key is necessary. |
| `z` | The redshift. The command divides the time since the explosion by 1 + z, unless `time_is_rest_frame` is `true`. |
| `dist_mpc` or `dist_modulus` | The distance in Mpc or the distance modulus. The command uses it to calculate the absolute magnitudes. Without these keys, a `z` above 0 gives the distance. |
| `a_v`, `r_v`, `e_bminusv` | The extinction, as for a reference spectrum. |
