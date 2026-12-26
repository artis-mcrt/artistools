import re
import typing as t
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import matplotlib.axes as mplax
import numpy as np
import polars as pl
import pytest

import artistools as at

pytestmark = pytest.mark.usefixtures("close_figures")


@mock.patch.object(mplax.Axes, "plot", side_effect=mplax.Axes.plot, autospec=True)
def test_hesma_plots_take_the_times_and_the_tables_of_each_file(
    mockplot: mock.MagicMock, tmp_path: Path, get_plot_xy: Callable[[t.Any], tuple[np.ndarray, np.ndarray]]
) -> None:
    """The action plotresspec takes the closest time and each table, and plotspectrum takes each file.

    The action plotresspec read the column 11.7935 and the tables 0 to 4 of every file. The action plotspectrum
    read the first file alone.

    The header of a HESMA spectrum gives the times with four decimals, and the lookup must find them. The lookup
    made the name of the column again with two decimals, thus it did not find "11.7935" or "0.0000".
    """
    resfile = tmp_path / "model_vspec_res.dat"
    tables = [
        f"0 10.0 12.0\n3000.0 {dirbin + 1.0} {dirbin + 2.0}\n4000.0 {dirbin + 3.0} {dirbin + 4.0}\n"
        for dirbin in range(2)
    ]
    resfile.write_text("# a comment line of the file\n" + "".join(tables), encoding="utf-8")
    at.hesma_scripts.main(
        argsraw=["plotresspec", "-hesmafile", str(resfile), "-timedays", "11.5", "-plotfile", str(tmp_path / "a.pdf")]
    )
    assert len(mockplot.call_args_list) == 2
    for dirbin, callargs in enumerate(mockplot.call_args_list):
        xarr, yarr = get_plot_xy(callargs)
        assert np.allclose(xarr, [3000.0, 4000.0])
        assert np.allclose(yarr, np.array([dirbin + 2.0, dirbin + 4.0]) * 1e-10, rtol=1e-6, atol=0.0)

    mockplot.reset_mock()
    specfiles = [tmp_path / "a_spec.dat", tmp_path / "b_spec.dat"]
    for specfile in specfiles:
        specfile.write_text("0.0000 11.7935 12.3456\n3000.0 1.0 2.0\n4000.0 3.0 4.0\n", encoding="utf-8")
    at.hesma_scripts.main(
        argsraw=["plotspectrum", "-hesmafile", *map(str, specfiles), "-timedays", "12", "-o", str(tmp_path / "plots")]
    )
    assert (tmp_path / "plots" / "hesma_plotspectrum.pdf").is_file()
    assert [callargs.kwargs["label"] for callargs in mockplot.call_args_list] == ["HESMA a_spec", "HESMA b_spec"]
    for callargs in mockplot.call_args_list:
        xarr, yarr = get_plot_xy(callargs)
        assert np.allclose(xarr, [3000.0, 4000.0])
        assert np.allclose(yarr, np.array([1.0, 3.0]) * 1e-10, rtol=1e-6, atol=0.0)
        axis = callargs.args[0]
        assert "Wavelength" in axis.get_xlabel()
        assert "at 1 Mpc" in axis.get_ylabel()


def test_hesma_vspecfiles_hold_each_virtual_spectrum(tmp_path: Path) -> None:
    """The file holds each of the ten virtual spectra, and each label names one observer.

    The ten observers of the model have the same cos(theta). The file held five spectra with equal labels.
    """
    with mock.patch.object(at.hesma_scripts, "get_model_name", return_value="Ni/Fe"):
        at.hesma_scripts.main(
            argsraw=["vspecfiles", str(at.get_path("testdata") / "vspecpolmodel"), "-o", str(tmp_path)]
        )
    assert (tmp_path / "Ni_Fe_vspec_res.dat").is_file()
    (hesmafile,) = tmp_path.glob("*_vspec_res.dat")
    lines = hesmafile.read_text(encoding="utf-8").splitlines()
    labels = re.findall(r"'([^']+)'", lines[0])
    assert len(set(labels)) == len(labels) == 10
    # the header line of each table starts with the column name 0
    assert sum(line.startswith("0 ") for line in lines) == 10


@pytest.mark.parametrize(
    ("action", "modelname", "outputname"),
    [
        (["vspecfiles"], "vspecpolmodel", "W7 w_ mixing_vspec_res.dat"),
        (["bollightcurve", "-timemin", "250", "-timemax", "300"], "testmodel", "doubledet_2021_W7 w_ mixing.dat"),
    ],
)
def test_hesma_files_take_a_model_name_with_a_slash(
    tmp_path: Path, action: list[str], modelname: str, outputname: str
) -> None:
    """A slash in plotlabel.txt gave the path of a folder that does not exist."""
    modelfolder = tmp_path / "model"
    modelfolder.mkdir()
    for path in (at.get_path("testdata") / modelname).iterdir():
        if path.name != "plotlabel.txt":
            (modelfolder / path.name).symlink_to(path)
    (modelfolder / "plotlabel.txt").write_text("W7 w/ mixing\n", encoding="utf-8")
    at.hesma_scripts.main(argsraw=[*action, "--modelpath", str(modelfolder), "-o", str(tmp_path / "out")])
    assert (tmp_path / "out" / outputname).is_file()


def test_hesma_width_luminosity_roundtrip(tmp_path: Path) -> None:
    """The widthluminosity action must build a file that plotwidthluminosity can read back.

    plotlightcurves writes the viewing angle file of a band such as NOT/B with a _ for each /, thus NOT_Bband_.
    The reader kept the /, and it looked for the file in a subfolder NOT. A direction bin with no flux in the band has
    a NaN fit. Its row had empty fields, and the next reader then took the direction bin as the peak magnitude.
    """
    (tmp_path / "NOT_Bband_testmodel_viewing_angle_data.txt").write_text(
        "dirbin peak_mag_polyfit risetime_polyfit deltam15_polyfit\n"
        + "".join(
            "7 NaN NaN NaN\n" if i == 7 else f"{i} {-19 + i / 100:.4f} {17.0:.4f} {1.0 + i / 100:.4f}\n"
            for i in range(100)
        ),
        encoding="utf-8",
    )

    at.hesma_scripts.main(
        argsraw=[],
        action="widthluminosity",
        band="NOT/B",
        modelname="testmodel",
        pathtofiles=tmp_path,
        outputpath=tmp_path,
    )

    widthlumfile = tmp_path / "testmodel_width-luminosity.dat"
    assert widthlumfile.is_file()
    dfwidthlum = at.misc.read_wsv(widthlumfile)
    assert dfwidthlum.columns == ["peakmag", "dm15", "angle_bin"]
    assert dfwidthlum["angle_bin"].to_list() == list(range(100))
    assert dfwidthlum.filter(pl.col("peakmag").is_null())["angle_bin"].to_list() == [7]

    # the folder also holds the viewing angle file, and the plot read it as a width-luminosity file
    plotfile = tmp_path / "widthlum.pdf"
    at.hesma_scripts.main(argsraw=["plotwidthluminosity", "-pathtofiles", str(tmp_path), "-plotfile", str(plotfile)])
    assert plotfile.is_file()


def test_hesma_width_luminosity_reads_the_fits_of_virtual_observers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The fits of the virtual observers have a _vpkt file, and the fits of the direction bins come first."""

    def write_fit_and_get_peakmag(datafile: str, peakmag: float) -> float:
        (tmp_path / datafile).write_text(
            f"dirbin peak_mag_polyfit risetime_polyfit deltam15_polyfit\n3 {peakmag} 17.0 1.1\n", encoding="utf-8"
        )
        at.hesma_scripts.main(
            argsraw=["widthluminosity", "-modelname", "m", "-pathtofiles", str(tmp_path), "-o", str(tmp_path), "-f"]
        )
        return float(at.misc.read_wsv(tmp_path / "m_width-luminosity.dat")["peakmag"].item())

    observerfile = "Bband_m_vpkt_viewing_angle_data.txt"
    assert np.isclose(write_fit_and_get_peakmag(observerfile, -18.5), -18.5)
    assert observerfile in capsys.readouterr().out

    assert np.isclose(write_fit_and_get_peakmag("Bband_m_viewing_angle_data.txt", -19.5), -19.5)
    assert "--modelname m_vpkt" in capsys.readouterr().err
