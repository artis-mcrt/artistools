# The windows of `--interactive`

The commands `plotspectra`, `plotlightcurves`, and `plotestimators` each have a viewer. A viewer is a window that
shows the plot beside controls for the options of the command. Give `--interactive` to open it:

```sh
artistools plotspectra -t 300 --interactive testmodel
```

![The window of the spectrum viewer, with the plot on the left and the controls on the right](examples/viewer_plotspectra.png)

## Installation

The windows need the package PySide6, which `artistools[extras]` installs (see [Installation](index.md#installation)).

## How a viewer works

A viewer makes a command from the values of its controls. Then it draws that command with the code of the command
itself. Thus the plot in the window is always the plot that the command gives in a terminal.

- The section "Command" shows the command of the plot. **Copy Command** in the Edit menu puts it on the clipboard.
- The section "Python" shows the same plot as a Python call. **Copy Python** puts it on the clipboard.
- The arguments of the command line give the first state of the window. For example,
  `artistools plotspectra -t 300 --showemission --interactive mymodel` opens the window with the emission plot at 300
  days.
- Each control has a tooltip that gives the help text of its option.
- An option with no control of its own is in the section "Other options".

The viewers also read [a model on a different host](remote.md), e.g.
`artistools plotspectra -t 300 --interactive vae26:~/scratch/mymodel`.

## The sections of the controls

Each viewer uses the same heading for the same section. These sections are in two or more of the viewers:

- "Data sources" (spectra and light curves) holds the list of the models and the reference files. **Add Model…** adds a
  model, and the field below the list adds a reference file. A double-click on a row opens the line properties of that
  series, e.g. the label and the colour.
- "Time" (spectra and estimators) selects the time or the range of timesteps. **Play** moves the time through the
  timesteps of the model.
- "Horizontal axis" sets the range and the scale of the horizontal axis. It also sets the unit (spectra) or the
  variable (estimators).
- "Vertical axis" (spectra and light curves) sets the quantity or the unit, the range, and the scale.
- "Viewing direction" (spectra and light curves) selects the direction bins and the averages over ϕ or θ (see
  [Direction bins](glossary.md#direction-bins)).
- "Figure" sets the format and the resolution of the figure file.

A click on the heading of a section opens or closes it.

## The mouse and the keys

| Action | Effect |
| --- | --- |
| Drag across the plot | Select the x range, e.g. the wavelength range of a spectrum. |
| Shift-drag up or down the plot | Select the y range (`--ymin` and `--ymax`). |
| Double-click the plot | Get the default x range. |
| Right-click the plot | Change the y scale, get the automatic y range, or copy or save the figure. |

**Keys and Mouse Actions** in the Help menu gives the keys of the window, e.g. the keys that move the time.

## Save the figure

The File menu has these actions:

- **Save Figure…** writes the figure to a file.
- **Save Figure with Command…** also writes a text file beside the figure, e.g. `spectrum.command.txt` for
  `spectrum.pdf`. The file gives the artistools version, the working folder, and the command that saved the figure. The
  folder and the command each have a line of their own, thus you can copy each one.
- **Export Animation…** writes the frames of **Play** to a file, in a viewer that has this action.

**Copy Figure** in the Edit menu puts the figure on the clipboard.

## Other actions of the menus

- **Open Model…** in the File menu opens a model folder in a new window, and **Open Recent** gives the last models.
- **Reload Data** in the File menu reads the files of the models again, e.g. while a run of ARTIS continues.
- **Undo** and **Redo** in the Edit menu go back and forward through the changes of the controls.
- **Cancel Plot** in the View menu stops a plot that takes too long.

## The spectrum viewer

The window of `plotspectra --interactive` also has these sections:

- "Emission and absorption" shows the emission and the absorption of each ion or process (see
  [the guide of plotspectra](guide-spectra.md#the-emission-and-the-absorption-of-each-ion)).
- "Measurements" shows the luminosity of each spectrum of the plot. A row gives the wavelength limits, the width of any
  gaps, and the integration rule. **Copy Row** puts the selected row on the clipboard.

## The light curve viewer

The section "Energy rates" of `plotlightcurves --interactive` adds the deposition rates and the emission rates of each
type of particle to the plot. A grey box shows a rate for which the models give no data.

```sh
artistools plotlightcurves --interactive testmodel
```

![The window of the light curve viewer](examples/viewer_plotlightcurves.png)

## The estimator viewer

The window of `plotestimators --interactive` also has these sections:

- "Subplots" holds one card for each subplot. The field of a card adds a variable or an expression to the subplot. It
  searches the names and the descriptions of the variables of the model.
- "Cells" selects the cells of the plot, e.g. one cell, a cone around an axis, or a plane of a 3D model.
- "Appearance" sets the legend, the font size, and the width of the lines.

```sh
artistools plotestimators nne --plot averageionisation Fe Co -t 6 --interactive \
    test-classicmode_3d
```

![The window of the estimator viewer, with one card for each of the two subplots](examples/viewer_plotestimators.png)
