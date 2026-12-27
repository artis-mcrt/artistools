"""Read the CMFGEN SN_HYDRO_DATA output files."""

import pathlib
import re
import sys
import typing as t

import numpy as np
import numpy.typing as npt


def readline_or_stop(fileobj: t.IO[str], filename: str, expected: str) -> str:
    """Return the next line of the file, or stop with a message at the end of the file."""
    line = fileobj.readline()
    if not line:
        msg = f"{filename} ended before {expected}"
        raise ValueError(msg)

    return line


def parse_mass_fractions(entries: list[str]) -> list[float]:
    """Return the mass fractions of one line. Give zero to a number that underflowed.

    CMFGEN leaves out the E of the exponent for a number below 1e-99, e.g. 1.0000000-100. Such a
    number is zero to the precision of this file. Every other token keeps its value.
    """
    return [0.0 if re.fullmatch(r"[0-9.]+-\d+", entry) else float(entry) for entry in entries]


def read_mass_fractions(
    fileobj: t.IO[str], filename: str, line: str, nzones: int, blocklabel: str, quiet: bool
) -> tuple[list[str], npt.NDArray[np.float64]]:
    """Return the words of the next heading with "mass fraction", and the mass fraction of each zone below it.

    line is the last line that the caller read, because that line can be the heading.
    """
    while "mass fraction" not in line:
        line = readline_or_stop(fileobj, filename, f"the mass fractions of {blocklabel}")
    headingwords = line.split()
    name = " ".join(line.partition("mass fraction")[0].split())
    ncol = 8
    massfracs = np.zeros(nzones)
    for firstzone in range(0, nzones, ncol):
        line = readline_or_stop(fileobj, filename, f"row {firstzone // ncol + 1} of the mass fractions of {name}")
        if "*0." in line:
            if not quiet:
                print(f" INFO - set mass fraction = 0.0 everywhere for {name}")
            return headingwords, np.zeros(nzones)
        entries = line.split()
        massfracs[firstzone : firstzone + len(entries)] = parse_mass_fractions(entries)
    return headingwords, massfracs


def rd_sn_hydro_data(file: str, quiet: bool = False) -> dict[str, t.Any]:
    """Read an SN_HYDRO_DATA or SN_HYDRO_FOR_NEXT_MODEL file into a dict of arrays, in order from vmin to vmax.

    Set quiet=True to disable verbose output.
    """
    MAX_POP_DIFF = 1e-5  # maximum absolute difference between sum(isofrac) and corresponding specfrac

    with pathlib.Path(file).open(encoding="utf-8") as f:
        nd, nspec, niso = 0, 0, 0
        time = 0.0
        while True:
            line = readline_or_stop(f, file, "the radius grid")
            if "Number of data points:" in line:
                nd = int(line.split()[4])
            elif "Number of mass fractions:" in line:
                nspec = int(line.split()[4])
            elif "Number of isotopes:" in line:
                niso = int(line.split()[3])
            elif "Time(days) since explosion:" in line:
                time = float(line.split()[3])
            elif "Radius grid" in line:
                if 0 in {nd, nspec, niso, time}:
                    sys.exit("nd, nspec, niso or model time undefined")
                break
        if not quiet:
            print(" *** INPUT FILE: " + file)
            print(" Number of data points:          " + str(nd))
            print(" Number of mass fractions:       " + str(nspec))
            print(" Number of isotopes:             " + str(niso))
            print(" Time(days) since explosion:     " + str(time))

        rad = np.zeros(nd)  # radius grid (10^10 cm)
        temp = np.zeros(nd)  # temperature (10^4 K)
        dens = np.zeros(nd)  # mass density (g/cm^3)
        atomdens = np.zeros(nd)  # atom density (/cm^3)
        ed = np.zeros(nd)  # electron density (/cm^3)
        okhydro = 0
        while okhydro == 0:
            if not line:
                line = readline_or_stop(f, file, "the mass fractions")
            if "Radius grid" in line:
                rad = np.fromfile(f, count=nd, sep=" ", dtype=float)
            elif "Temperature" in line:
                temp = np.fromfile(f, count=nd, sep=" ", dtype=float)
            elif "Density" in line:
                dens = np.fromfile(f, count=nd, sep=" ", dtype=float)
            elif "Atom density" in line:
                atomdens = np.fromfile(f, count=nd, sep=" ", dtype=float)
            elif "Electron density" in line:
                ed = np.fromfile(f, count=nd, sep=" ", dtype=float)
            elif "mass fraction" in line:
                if len(dens) != nd or not np.all(np.isfinite(dens) & (dens > 0.0)):
                    msg = f"The Density section of {file} must give a finite mass density above zero for each shell"
                    raise ValueError(msg)
                for quantity, values in (
                    ("radius", rad),
                    ("temperature", temp),
                    ("atom density", atomdens),
                    ("electron density", ed),
                ):
                    if values[0] == 0.0:
                        sys.exit(f"Error reading SN hydro data: the first value of the {quantity} is zero")
                okhydro = 1
            if okhydro == 0:
                line = ""
        if not quiet:
            print(" INFO - Read in hydro grid vectors")

        rad_cgs = rad * 1e10  # rad in cm
        # a shell goes from one mid-point between two radii to the next. The first and the last radius are also edges
        shelledges = np.concatenate([rad_cgs[:1], 0.5 * (rad_cgs[1:] + rad_cgs[:-1]), rad_cgs[-1:]])
        # the radii decrease, thus the difference of the cubes is negative
        dmass = -np.diff(shelledges**3) * 4.0 / 3.0 * np.pi * dens  # g
        if not quiet:
            print(" INFO - Computed shell volumes and masses")

        spec = []
        specfrac = np.zeros((nd, nspec))
        for ispec in range(nspec):
            (name, *_), specfrac[:, ispec] = read_mass_fractions(
                f, file, line, nd, f"species {ispec + 1} of {nspec}", quiet
            )
            spec.append(name)
            line = ""
        if not quiet:
            print(" INFO - Read in species mass fractions")

        iso = []
        aiso = np.zeros(niso, dtype="int32")
        isofrac = np.zeros((nd, niso))
        for iiso in range(niso):
            (name, massnumber, *_), isofrac[:, iiso] = read_mass_fractions(
                f, file, line, nd, f"isotope {iiso + 1} of {niso}", quiet
            )
            iso.append(name)
            aiso[iiso] = int(massnumber)
        if not quiet:
            print(" INFO - Read in isotope mass fractions")

    # check sum isotope mass fractions = species mass fractions
    for s in set(iso):
        sumisofrac = isofrac[:, [name == s for name in iso]].sum(axis=1)
        absdiff = np.abs(specfrac[:, spec.index(s)] - sumisofrac)
        # 0/0 gives NaN, which passes the check, thus a zone with no isotope compares the absolute difference
        relabsdiff = np.divide(absdiff, sumisofrac, out=absdiff.copy(), where=sumisofrac > 0)
        if np.max(relabsdiff) > MAX_POP_DIFF:
            sys.exit(f"ERROR - Maximum relative difference > MAX_POP_DIFF for species {s:s}")

    # CMFGEN's grid moves inward from vmax to vmin
    return {
        "nd": nd,
        "time": time,
        "rad": rad[::-1],
        "dens": dens[::-1],
        "spec": spec,
        "specfrac": specfrac[::-1, :],
        "iso": iso,
        "aiso": aiso,
        "isofrac": isofrac[::-1, :],
        "dmass": dmass[::-1],
    }
