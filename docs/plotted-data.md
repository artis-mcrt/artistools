# The plotted data as text

Each plot command has the options `--print-data` and `--write-data`. They give the data of the plot as text.

`--print-data` prints the tables of the plotted data to the standard output, and the progress messages go to the standard error. `--write-data` writes each table to a file beside the figure, and replaces an existing file with no prompt. `--output-format` sets the format of both:

| Format | Standard output | Files | Missing value |
| --- | --- | --- | --- |
| `text` (default) | each table, with an empty line between the tables of one figure | `.txt` | `nan` |
| `csv` | the main table alone | `.csv` | an empty field |
| `json` | one object with a key for each table | `.json`, with the keys `comments` and `rows` | `null`, also for NaN and infinity |

In the text format, a space separates the values, and a value or a column name that contains a space has quotes. The comments of a file give the artistools version, the time, the working folder, the command, and the meaning of each usual column. In a text or CSV file, each comment line starts with `#`.

For example, this command writes the electron temperature against the velocity at 300 days to `te.txt`, and a summary of each series to `te_summary.txt`:

```sh
artistools plotestimators Te -t 300 mymodel --write-data -o te.pdf
```

Read a text file with `pl.read_csv(path, separator=" ", comment_prefix="#", null_values="nan")`, or with `sep=" "` and `comment="#"` in pandas. These readers take one table, thus use `--write-data` or `json` for a command that gives more than one table or figure.

The main table has the name of the figure, and the key `data` in JSON. Each other table adds its own name, e.g. the key `summary` and the file `<figure>_summary.txt`. For example, `plotspectra` can give these tables:

- `summary`: the summary of each series;
- `references`: the reference spectra;
- `grid2`: the models with a second wavelength grid;
- `residuals` and `residualcurves`: the statistics and the curves of the residual panel.

The window of `plotspectra --interactive` shows the luminosity of each spectrum of the plot in its section Measurements. A row gives the wavelength limits, the width of any gaps, and the integration rule. **Copy Row** puts the selected row on the clipboard.
