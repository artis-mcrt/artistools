# Recipes for questions about why a model behaves as it does

Each recipe answers one type of question with a tested example. SKILL.md gives the rules for all the data, and
`physics.md` explains the physics. Give the timestep, its mid time, and the number of cells with each answer.

## The energy budget at a time

Question: where does the deposited energy go, and does the luminosity agree with the deposition?

- ARTIS finds the Te at which the heating equals the cooling. A cell in LTE (see `physics.md`) and a cell at `MINTEMP`
  or `MAXTEMP` have no such balance. ARTIS writes no rates in the first timestep of a restarted run. The first table
  counts these cells, and the second table does not include them.
- In each other cell, the heating and the cooling can differ by more than 1 % for these reasons:
  - One pass of the solver changes Te by a factor of 2 or less. If the last pass reaches this factor, the cell has no
    balance. The logs `output_*.txt` name each such pass with `T_e damping`. A model with NLTE levels has many passes in
    a timestep, thus a later pass can reach the balance.
  - From the timestep `NLTE_TIME_DEPENDENT_FIRST_TIMESTEP`, the balance includes the change of the thermal energy. The
    estimators do not give this term. The logs give it as `heat-capacity term of the thermal balance`.
  - The solver finds Te with an accuracy of 0.1 %, which can change the cooling by a few per cent.
- With `WRITE_ION_HEATING_COOLING_RATES`, ARTIS also writes the part of each ion, e.g. `heating_coll_Fe_II`. The
  total, e.g. `heating_coll`, already includes these parts, thus the recipe adds only the totals.
- `heating_dep` is the part of the deposition that heats the electrons. The other part ionises and excites the ions.
- A cell in LTE gives no heating and cooling rates. In an early timestep, these cells can hold most of the deposition.
  Thus the sum of `heating_dep` can be much less than the deposition in `deposition.out`.
- ARTIS calculates `heating_dep` from the deposition rates of its row. A Monte Carlo rate, e.g. of the gamma rays, is
  from the previous timestep. An analytic rate is from the timestep of the row (see "Estimators" in SKILL.md). Thus
  `heating_dep` can differ from the value of `deposition.out` at the same timestep.
- `deposition.out` gives the deposition of all the ejecta. The comoving-frame luminosity of the light curve gives the
  energy that escapes. Before the peak of the light curve, the ejecta keep a part of the deposited energy as
  radiation, thus the luminosity is less than the deposition. After the peak, the luminosity can be more than the
  deposition.

```python
import re

import artistools as at
import polars as pl
from artistools.constants import Lsun_to_erg_per_s

modelpath = "."
timestep = at.get_timestep_of_timedays(modelpath, 10)
tmid_days = at.get_timestep_times(modelpath, loc="mid")[timestep]
lfcells = at.scan_estimators(modelpath, timestep=timestep, join_modeldata=True)
columns = lfcells.collect_schema().names()
# a ratio, e.g. heating_heating_dep/total_dep, and the part of each ion, e.g. heating_coll_Fe_II, are not totals
heatingcols = [col for col in columns if re.fullmatch(r"heating_[a-z]+", col)]
coolingcols = [col for col in columns if re.fullmatch(r"cooling_[a-z]+", col)]
temperaturelimits = [
    float(value) for name in ("MINTEMP", "MAXTEMP") if (value := at.misc.get_artis_option(modelpath, name)) is not None
]
heating = pl.sum_horizontal(heatingcols)
cooling = pl.sum_horizontal(coolingcols)
cellstate = (
    pl
    .when((pl.col("W") == 1.0) & (pl.col("Te") == pl.col("TR")) & (pl.col("Te") == pl.col("TJ")))
    .then(pl.lit("LTE"))
    .when(pl.col("Te").is_in(temperaturelimits))
    .then(pl.lit("at a temperature limit"))
    .when(cooling == 0.0)
    .then(pl.lit("no rates"))
    .when(((heating / cooling) - 1.0).abs() > 0.01)
    .then(pl.lit("rates differ by more than 1 %"))
    .otherwise(pl.lit("rates agree within 1 %"))
)
lfcells = lfcells.with_columns(cellstate=cellstate)
pl.Config.set_tbl_rows(-1)
print(f"timestep {timestep}, mid time {tmid_days:.2f} days")
print(
    lfcells
    .group_by("cellstate")
    .agg(
        pl.len().alias("cellcount"),
        (heating * pl.col("volume")).sum().alias("heating_erg/s"),
        (cooling * pl.col("volume")).sum().alias("cooling_erg/s"),
    )
    .sort("cellstate")
    .collect()
)
print(
    lfcells
    .filter(pl.col("cellstate").str.starts_with("rates"))
    .group_by("cellstate")
    .agg(*((pl.col(col).fill_null(0.0) * pl.col("volume")).sum().alias(col) for col in heatingcols + coolingcols))
    .collect()
    .unpivot(index="cellstate", variable_name="process", value_name="rate_erg/s")
    .with_columns(kind=pl.col("process").str.split("_").list.first())
    .with_columns(fraction=pl.col("rate_erg/s") / pl.col("rate_erg/s").sum().over("cellstate", "kind"))
    .sort(["cellstate", "kind", "rate_erg/s"], descending=[False, False, True])
)

dfdep = at.scan_deposition(modelpath).filter(pl.col("timestep") == timestep).collect()
dflc = at.lightcurve.scan_lightcurve(at.lightcurve.find_lightcurve_file(modelpath))[-1].collect()
lcrow = dflc.with_columns(dt=(pl.col("time_days") - tmid_days).abs()).sort("dt").head(1)
print(f"deposition {dfdep['total_dep_Lsun'].item() * Lsun_to_erg_per_s:.4g} erg/s")
luminosity_cmf, lctime_days = lcrow.select("luminosity_cmf_erg/s", "time_days").row(0)
print(f"comoving-frame luminosity {luminosity_cmf:.4g} erg/s at {lctime_days:.2f} days")
```

## The temperature and the cooling of the regions of the ejecta

Question: which process cools each region of the ejecta, and why is Te high or low there?

- The `cooling_` columns give the rates of the processes that remove energy from the electrons. `cooling_coll` holds
  the collisional excitation and the collisional ionisation. ARTIS also uses these columns, except `cooling_adiabatic`,
  to select the channel of each k-packet. Thus the main process of these columns shows how the thermal energy becomes
  radiation.
- Use the velocity of each cell to make the regions. The ejecta expand homologously, thus the velocity of a cell
  gives its position.
- The recipe removes the cells in LTE, at a temperature limit, or with no rates. In steady state, it also removes each
  cell whose heating and cooling differ by more than 1 %. In a time-dependent timestep, it keeps these cells, because
  their Te can be correct. The Te of a cell at the limit of a factor of 2 is not correct (see "The energy budget at a
  time").
- A region can have a high Te because its cooling is weak, e.g. because of a low density or few ions with strong
  lines. Compare the cooling of a region with its heating.

```python
import re

import artistools as at
import numpy as np
import polars as pl
from artistools.constants import km_to_cm

modelpath = "."
timestep = at.get_timestep_of_timedays(modelpath, 10)
nbins = 5
lfcells = at.scan_estimators(modelpath, timestep=timestep, join_modeldata=True)
columns = lfcells.collect_schema().names()
# the part of each ion, e.g. cooling_coll_Fe_II, is also in the total of its process, e.g. cooling_coll
heatingcols = [col for col in columns if re.fullmatch(r"heating_[a-z]+", col)]
coolingcols = [col for col in columns if re.fullmatch(r"cooling_[a-z]+", col)]
temperaturelimits = [
    float(value) for name in ("MINTEMP", "MAXTEMP") if (value := at.misc.get_artis_option(modelpath, name)) is not None
]
islte = (pl.col("W") == 1.0) & (pl.col("Te") == pl.col("TR")) & (pl.col("Te") == pl.col("TJ"))
isunbalanced = ((pl.sum_horizontal(heatingcols) / pl.sum_horizontal(coolingcols)) - 1.0).abs() > 0.01
# None shows an older ARTIS version, which uses the steady state, or a model with no artisoptions.h
firsttimedependent = at.misc.get_artis_option(modelpath, "NLTE_TIME_DEPENDENT_FIRST_TIMESTEP")
istimedependent = firsttimedependent not in {None, "std::nullopt"} and timestep >= int(firsttimedependent)
print(f"time-dependent: {istimedependent} (NLTE_TIME_DEPENDENT_FIRST_TIMESTEP is {firsttimedependent})")
hasnorates = pl.sum_horizontal(coolingcols) == 0.0
isleftout = islte | pl.col("Te").is_in(temperaturelimits) | hasnorates | (isunbalanced & (not istimedependent))
leftoutcount = lfcells.select(isleftout.sum()).collect().item()
print(f"removed {leftoutcount} cells in LTE, at a temperature limit, with no rates, or with no thermal balance")
vmax = lfcells.select(pl.col("vel_r_mid").max()).collect().item()
dfregions = (
    lfcells
    .filter(~isleftout)
    .with_columns(velbin=(pl.col("vel_r_mid") / vmax * nbins).floor().clip(0, nbins - 1).cast(pl.Int32))
    .group_by("velbin")
    .agg(
        pl.len().alias("cellcount"),
        (pl.col("vel_r_mid").min() / km_to_cm).alias("vmin_km/s"),
        (pl.col("vel_r_mid").max() / km_to_cm).alias("vmax_km/s"),
        ((pl.col("Te") * pl.col("mass_g")).sum() / pl.col("mass_g").sum()).alias("Te_massweighted"),
        *((pl.col(col).fill_null(0.0) * pl.col("volume")).sum().alias(col) for col in coolingcols),
    )
    .sort("velbin")
    .collect()
)
coolingrates = dfregions.select(coolingcols).to_numpy()
totalcooling = coolingrates.sum(axis=1)
dfregions = dfregions.with_columns(
    dominant=pl.Series([coolingcols[index] for index in np.argmax(coolingrates, axis=1)], dtype=pl.String),
    dominant_fraction=pl.Series(
        np.divide(coolingrates.max(axis=1), totalcooling, out=np.zeros(len(totalcooling)), where=totalcooling > 0)
    ),
)
print(dfregions.drop(coolingcols))
```

## The balance of ionisation and recombination

Question: which process sets the ionisation of an ion, and is the ionisation in balance?

- The ionisations per second from ion i are (`gamma_R_<i>` + `gamma_NT_<i>`) × `nnion_<i>` × `volume`. The
  recombinations per second to ion i are `Alpha_R*nne_<i+1>` × `nnion_<i+1>` × `volume`.
- The output of an ARTIS after June 2022 has no recombination rate. For such a model, compare only the ionisation
  processes (see "Ionisation processes" in SKILL.md).
- A ratio of the ionisations to the recombinations that is not near 1 can have these causes:
  - the collisional ionisation and recombination, which these columns do not include;
  - the charge transfer;
  - the time-dependent term of `NLTE_TIME_DEPENDENT_FIRST_TIMESTEP`;
  - the Monte Carlo noise of `gamma_R_`.

```python
import artistools as at
import polars as pl

modelpath = "."
timestep = at.get_timestep_of_timedays(modelpath, 50)
lfcells = at.scan_estimators(modelpath, timestep=timestep, join_modeldata=True)
columns = lfcells.collect_schema().names()
recombinationprefix = next(
    (prefix for prefix in ("Alpha_R*nne_", "AlphaR*nne_") if any(col.startswith(prefix) for col in columns)), ""
)
pairs = []
for col in columns:
    if col.startswith("gamma_R_") and not col.startswith("gamma_R_integral"):
        ion = col.removeprefix("gamma_R_")
        atomic_number, ion_stage = at.get_ion_tuple(ion)
        upperion = at.get_ionstring(atomic_number, ion_stage + 1, sep="_")
        if recombinationprefix and f"{recombinationprefix}{upperion}" in columns:
            pairs.append((ion, upperion))
if not pairs:
    print("This model has no recombination rates. ARTIS wrote them only until June 2022.")
else:

    def get_ionisation_expr(ion: str) -> pl.Expr:
        nonthermal = pl.col(f"gamma_NT_{ion}").fill_null(0.0) if f"gamma_NT_{ion}" in columns else pl.lit(0.0)
        return (pl.col(f"gamma_R_{ion}").fill_null(0.0) + nonthermal) * pl.col(f"nnion_{ion}") * pl.col("volume")

    dftotals = lfcells.select(
        *(get_ionisation_expr(ion).sum().alias(f"ionisations_{ion}") for ion, _ in pairs),
        *(
            (pl.col(f"{recombinationprefix}{upperion}") * pl.col(f"nnion_{upperion}") * pl.col("volume"))
            .sum()
            .alias(f"recombinations_{ion}")
            for ion, upperion in pairs
        ),
    ).collect()
    dfbalance = pl.DataFrame({
        "ion": [ion for ion, _ in pairs],
        "ionisations_per_s": [dftotals[f"ionisations_{ion}"].item() for ion, _ in pairs],
        "recombinations_per_s": [dftotals[f"recombinations_{ion}"].item() for ion, _ in pairs],
    }).with_columns(ratio=pl.col("ionisations_per_s") / pl.col("recombinations_per_s"))
    print(dfbalance)
```

## The region where a spectral feature forms

Question: at which velocities do the packets of a spectral feature last interact, and which lines emit them?

- `artistools plotlastpacketinteraction <modelpath> -t <days> --groupby line --lambdamin <Å> --lambdamax <Å>` plots the
  luminosity of each line of the last emission against the radial velocity of the last interaction. The command warns
  for a group with a relative error above 10 %. It has these options:
  - `--groupby ion` and `--groupby element` give larger groups.
  - `--absorption` selects the packets by the wavelength of their last absorption. It also groups them by the element,
    the ion, or the line of that absorption.
  - `--velocitykind lineofsight` takes the line-of-sight velocity, positive towards the observer. Use it for a P Cygni
    profile. Only that velocity separates the gas that moves towards the observer from the gas that moves away. The
    blue absorption comes from the gas that moves towards the observer.
  - `--print-data` gives the values and the number of packets in each bin. Its summary table gives one row for each
    group, with these columns:
    - the luminosity;
    - the number of packets;
    - the relative error `luminosity_relative_error`;
    - the quartiles of the velocity, with the energy `e_rf` of each packet as the weight.
- `artistools plotlinecontributions -t <days> --lambdamin <Å> --lambdamax <Å> <modelpath>` plots the Sobolev emission
  and the median tau_sobolev of the strongest lines against velocity, from the level populations. `--rankby tau`
  selects the lines with the largest tau_sobolev, e.g. for an absorption trough. The summary table of
  `--print-data` gives the velocity range where the median tau_sobolev is above 1, and the quartiles of the velocity
  of the emission.
- `em_posx`, `em_posy`, `em_posz`, and `em_time` give the place and the time of the last emission or scattering of a
  packet. `at.packets.get_emission_velocity_expr("em")` gives its radial velocity.
- An `emissiontype` of 0 or more is the row of the line in `linelist.out`. Thus the packets of a line feature show
  the lines that emit in the wavelength range.
- Divide the sum of `e_rf` by the number of ranks that the reader used. The result is the energy in ergs that
  escapes in all directions and arrives in the selected time range. It is not a luminosity.
  The fraction for each line uses the energy of all packets with a line identifier in the selected range.
  The relative Monte Carlo error of the energy is `sqrt(sum(e_rf²)) / sum(e_rf)`.
- The packets give the region where the radiation last interacts. This region can be different from the region where
  the line absorbs, e.g. for a P Cygni absorption trough.
- If the range has few packets, the answer has much Monte Carlo noise. Give the number of packets and the relative
  error with each answer.
- `plotlinecontributions` gives the time t since the explosion, and the packet commands give the arrival time. A
  distant observer sees the light of the cells at the radial velocity v from t (1 - v / c) to t (1 + v / c). The log of
  `plotlinecontributions` gives the timesteps of the packet commands that hold this light.
- The packets give the last interaction alone. `artistools linecontributions` gives the lines from the level populations
  of each cell. It does not count packets, thus a range with few packets gives no additional noise.
- The tau_sobolev of `linecontributions` shows where a line can absorb, e.g. for a P Cygni absorption trough. The
  emission of `linecontributions` is the energy that leaves the resonance region of the line each second. It is not the
  flux that escapes the ejecta. Compare it with the packets before you give an answer.

```python
import artistools as at
import polars as pl
from artistools.constants import c_ang_per_s
from artistools.constants import km_to_cm

modelpath = "."
lambdamin, lambdamax = 3500.0, 4500.0
timestepmin, timestepmax, daysmin, daysmax = at.misc.get_time_range(modelpath, timemin=10, timemax=12)
if timestepmin < 0:
    msg = "The time range is outside the model"
    raise ValueError(msg)
nranks, lfpackets = at.packets.scan_packets(modelpath, escape_type="TYPE_RPKT")
dfpackets = (
    lfpackets
    .filter(pl.col("t_arrive_d").is_between(daysmin, daysmax, closed="left"))
    .with_columns(lambda_angstroms=c_ang_per_s / pl.col("nu_rf"))
    .filter(pl.col("lambda_angstroms").is_between(lambdamin, lambdamax))
    .with_columns(emission_velocity_km_s=at.packets.get_emission_velocity_expr("em") / km_to_cm)
    .select("e_rf", "emissiontype", "emission_velocity_km_s")
    .collect()
)
print(f"{dfpackets.height} packets from {lambdamin} to {lambdamax} Å, from {daysmin:.2f} to {daysmax:.2f} days")
if dfpackets.height > 0:
    # the packet energy is the weight, as in plotlastpacketinteraction
    print(
        dfpackets.select(
            at.misc.get_weighted_quantile_expr("emission_velocity_km_s", "e_rf", quantile).alias(f"q{quantile:.2f}")
            for quantile in (0.1, 0.5, 0.9)
        )
    )
    dflines = at.atomic.scan_linelist(modelpath).collect()
    energy = pl.col("e_rf").cast(pl.Float64)
    dfgroups = (
        dfpackets
        .filter(pl.col("emissiontype") >= 0)
        .join(dflines, left_on="emissiontype", right_on="lineindex", how="left")
        .group_by("atomic_number", "ion_stage", "lambda_angstroms")
        .agg(
            energy_erg=energy.sum() / nranks,
            relative_error=energy.pow(2).sum().sqrt() / energy.sum(),
            packetcount=pl.len(),
        )
        .with_columns(fraction=pl.col("energy_erg") / pl.col("energy_erg").sum())
        .sort("energy_erg", descending=True)
    )
    print(dfgroups.head(10))
```

## A spectral feature in one direction and not in a different direction

Question: why does the spectrum of one viewing direction have a feature, e.g. a P Cygni profile of Sr II, that the
spectrum of a different direction does not have?

Do these steps in this sequence, for each direction bin. Steps 1 and 2 use the arrival time t_a. Steps 3 to 6 use the
time since the explosion, t = t_a / (1 - v / c), where v is the median of step 2.

This relation is for the point of the photosphere that is nearest to the observer. The gas there moves directly towards
the observer at the velocity v. For other gas, use the velocity along the line of sight in place of v. This velocity is
approximately zero at the edge of the photosphere, thus t is approximately t_a there. The light that leaves the
photosphere and arrives at t_a thus has a range of t, from t_a to t_a / (1 - v / c). If the cells change much in this
range, do steps 3 to 6 at both limits.

1. Compare the spectra: `artistools plotspectra <modelpath> --frompackets -t <days> --dirbin 50 90
   --average-over-phi-angle`. Give the wavelength of the trough and the velocity that it gives for each line.
2. Find the velocity where the continuum forms: `artistools plotlastinteractionvelocity <modelpath> --lambdamin <Å>
   --lambdamax <Å> --dirbin 50 90 --average-over-phi-angle`. Use a wavelength range with no strong line, e.g. a range at
   a shorter wavelength than the trough. The command gives a median for each timestep. The median at the time t_a is an
   estimate of the velocity of the photosphere in that direction. The quartiles show the width of the region.
3. Compare the optical depth of the lines in the cells of each direction: `artistools plotlinecontributions <modelpath>
   -t <days> --lambdamin <Å> --lambdamax <Å> --dirbin 90 --average-over-phi-angle`. These are the cells in the costheta
   bin of direction bin 90, at each ϕ. For the cells near the equator, give `--dirbin 50 --average-over-phi-angle`.
   Use only the cells in front of the photosphere, i.e. at a radial velocity above the median of step 2. There, a line
   absorbs the fraction `1 - exp(-tau_sobolev)` of the light of each ray that crosses it, e.g. 39 % at 0.5. Thus an
   optically thin line can also make a trough. Step 4 includes the fraction of the photosphere that the line covers.
4. Estimate the trough: `artistools plotlinecontributions <modelpath> -t <days> --lambdamin <Å> --lambdamax <Å> --rankby
   tau --troughdirbin 90 --average-over-phi-angle --photospherevelocity <v>`. Give the median of step 2 and its unit as
   `<v>`, e.g. `0.157c` or `47000km/s`. Do not give `--dirbin`. The estimate needs all the cells in front of the
   photosphere.

   The estimate has no emission of the lines, no limb darkening, and only the ranked lines. If the estimate gives a
   deep trough and the spectrum does not, the emission of the lines can fill the trough. As an alternative, lines of
   different ions can change the feature.
5. Compare the line blanketing of each direction: `artistools plotopacity --modelpath <modelpath> -t <days> --vmin <v>
   --costhetamin 0.8 --cellaverage median --write-data -o pole.pdf`, with the median of step 2 as `--vmin`. Then run the
   same command with `--costhetamin 0 --costhetamax 0.2 -o equator.pdf`. The median is better than the mean here,
   because a few dense cells can make the means of the two directions almost equal. The expansion opacity sums all the
   lines of all the ions. A larger opacity at the wavelengths of the trough and of the continuum on its blue side can
   hide the feature. Compare the opacity at these wavelengths with the opacity at the wavelength of the line.
6. Compare the composition of the cells of each direction, e.g. `artistools plotestimators Ye init_X_Sr -t <days>
   --dirbin 90 --average-over-phi-angle <modelpath> --print-data --quiet`. Examples of the values are:
   - Ye;
   - the mass fraction of the element, e.g. `init_X_Sr`;
   - the lanthanide mass fraction, `init_X_lanthanides`;
   - the ion fraction.

Possible errors:

- `--absorption` gives the last absorption of the packets that escape toward the observer. A trough is the radiation
  that the line removes from the line of sight. The two are different, thus similar fractions from `--absorption` in
  two directions do not show that the troughs are similar.
- A few dense cells can make the mean tau_sobolev of a bin much larger than its median. Use the median and the volume
  fraction with tau_sobolev above 1, which the bin table of `plotlinecontributions` gives. The summary table gives
  the velocity range where the median is above 1.
- By default, the velocity of the last interaction is a radial velocity. Give `--velocitykind lineofsight` for the
  velocity along the line of sight. An electron scattering is also a last interaction. In a kilonova, a range with no
  strong line still holds many weak lines.
- The trough estimate takes a sharp photosphere and pure absorption. If many lines are optically thick in front of the
  photosphere (step 5), the light scatters many times, and the estimate gives a trough that is too deep.
- `plotlinecontributions` and `linecontributions` calculate each pair of a cell and a line. For a wide range with all
  the ions of a kilonova, give `--ions` or `--taumin 1`. `--taumin` leaves out each line that cannot reach that
  tau_sobolev in any cell. In `plotlinecontributions`, use `--taumin` with `--rankby tau`. An optically thin line can
  emit much, and the ranking by emission and the emission fractions take only the lines that `--taumin` keeps.
- `--dirbin 90 --average-over-phi-angle` holds the directions with 0.8 ≤ cos θ ≤ 1, i.e. 0° to 37°, as a mean over
  phi. `--dirbin 90` alone is one direction bin of that cone, as in `plotspectra`. `--costhetamin 0.8` selects the
  cells of the same cone. A 1D model has no direction.
