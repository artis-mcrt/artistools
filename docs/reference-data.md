# Reference data

A plot can show an observed spectrum or an observed light curve beside the models. artistools holds some of these
files in `artistools/data/refspectra` and `artistools/data/lightcurves`.

## Reference spectra

Give the file name of a reference spectrum as a positional argument of `plotspectra`, beside the model paths:

```sh
artistools plotspectra -t 300 mymodel 2003du_20031213_3219_8822_00.txt
```

This example shows how to put two spectra on the same axes. The two spectra have different time origins:

- The model time is 300 days after the explosion.
- The label `SN2003du +221.3d` gives the time after the maximum in the B band (Stanishev et al. 2007, A&A, 469, 645-661,
  doi:10.1051/0004-6361:20066020).

The maximum in the B band was approximately 21 days after the explosion (Tanaka et al. 2011, MNRAS, 410, 1725-1737,
arXiv:1008.3140). Thus the observation is at approximately 242 days after the explosion. Use `-t 242` to compare the
two spectra at the same time.

The reference metadata gives a distance of 30.47 megaparsecs (Mpc). The command uses this distance for the plot.
The metadata gives no redshift, so the command warns that it assumes `z = 0`.

For the model, `--print-data` gives the flux density `f_lambda` at 1 Mpc.
In this example, the command divides that value by `30.47²` to get `flux_plotted`.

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

Give the file names of reference light curves with `--reflightcurves` of `plotlightcurves`. `plotlightcurves --help`
gives the other options of the bands and the magnitudes.
