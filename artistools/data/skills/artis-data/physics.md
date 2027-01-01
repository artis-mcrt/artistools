# The physics of ARTIS

This file explains the physical quantities of ARTIS, how ARTIS calculates them, and the papers that describe the
methods. Read it to explain the behaviour of a model. An example is a cell with a high temperature or an unusual
ionisation. SKILL.md gives the readers, and `quantities.md` gives the columns of each file. The "References" section
gives the full reference of each paper.

ARTIS is a code for the 3D, time-dependent radiative transfer in supernovae and kilonovae. It uses the Monte Carlo
method (Sim 2007; Kromer & Sim 2009). The solver of the NLTE populations and of the non-thermal electrons comes from
Shingles et al. (2020).

## Energy packets

ARTIS moves indivisible packets of energy through the cells (Lucy 2002, 2003, 2005). A packet changes its type when
it interacts:

- A **pellet** holds the energy of a radioactive decay. The pellet decays at a sampled time. Then it becomes a
  gamma-ray packet, a fast lepton, an alpha particle, or a fission product. If a pellet decays before the start of the
  simulation, it becomes an r-packet at the start. A black body gives the frequency of this r-packet.
- A **gamma-ray packet** interacts by Compton scattering, photoelectric absorption, or pair production. The energy
  that it gives to the matter becomes the `deposition_gamma` estimator.
- A **fast lepton** is a non-thermal electron or positron. With the Spencer-Fano solution, it gives its energy to
  heating, ionisation, and excitation (see "Non-thermal electrons"). Before the first solution of a cell, 97 % goes into
  heating and 3 % into ionisation. With a different `NT_SCHEME`, or in an optically thick cell, all its energy goes into
  heating. An alpha particle and a fission product always give all their energy to heating.
- A **k-packet** is the thermal kinetic energy of the gas. ARTIS selects its next channel with a probability that is
  proportional to the cooling rate of that channel. The channels are free-free, free-bound, and collisional. Thus the
  `cooling_` columns also show where the thermal energy goes. If `RPKT_BOUNDBOUND_THERMALISATION_PROBABILITY` is 0 or
  more, the cooling rates do not select the channel. The k-packet then emits an r-packet from the thermal emission of
  the cell.
- A **macro atom** is an ion that holds the energy of a packet in an excited level (Lucy 2002, 2003). A bound-bound or
  a bound-free absorption of an r-packet activates it. A collisional or a non-thermal excitation or ionisation also
  activates it. The macro atom makes internal transitions until it emits an r-packet or it becomes a k-packet.
- An **r-packet** is ultraviolet, optical, or infrared radiation. An r-packet that leaves the grid adds to the spectra
  and the light curves. In the ejecta, it has these interactions:
  - An electron scattering changes its direction.
  - A free-free absorption makes it a k-packet.
  - A bound-bound absorption activates a macro atom. If `RPKT_BOUNDBOUND_THERMALISATION_PROBABILITY` is 0 or more, there
    is no macro atom. With that probability, the r-packet then gets a new frequency from the thermal emission of the
    cell. It scatters otherwise.
  - A bound-free absorption activates a macro atom with the probability nu_edge / nu. Here, nu is the frequency of the
    r-packet, and nu_edge is the frequency of the ionisation edge. Otherwise, the r-packet becomes a k-packet.
- A **virtual packet** gives the spectrum for one viewing direction with less noise (Bulla, Sim & Kromer 2015). The
  option `VPKT_ON` turns the virtual packets on. ARTIS writes each of them to `vpackets/` only with the option
  `VPKT_WRITE_CONTRIBS`.

## The radiation field and the temperatures

ARTIS adds the path lengths of the r-packets in a cell to get the mean intensity J and its mean frequency (Kromer &
Sim 2009). Each temperature stays in the range from `MINTEMP` to `MAXTEMP`. In the first timestep of a model, the three
temperatures come from the energy of the earlier decays. With `INITIAL_PACKETS_ON`, the energy of the column `q` of
`model.txt` adds to this energy. At the start of each timestep, ARTIS calculates these values for each cell:

- `TJ`, the temperature of a black body with the same J: TJ = (pi J / sigma)^(1/4), with sigma the Stefan-Boltzmann
  constant;
- `TR`, the temperature of a black body with the same mean frequency nu_bar: TR = h nu_bar / (3.832 k), with h the
  Planck constant and k the Boltzmann constant;
- `W`, the dilution factor: W = pi J / (sigma TR^4). A value below 1 shows a radiation field that is weaker than a
  black body at TR, e.g. far from the source of the radiation;
- `Te`, the electron temperature. ARTIS finds the Te at which the heating rate equals the cooling rate. If no Te from
  `MINTEMP` to `MAXTEMP` gives this balance, ARTIS sets Te to one of the two limits. Each pass of the solver changes
  Te by a factor of 2 or less. From the timestep `NLTE_TIME_DEPENDENT_FIRST_TIMESTEP`, the balance also includes the
  rate at which the gas stores thermal energy, if the cell has an NLTE solution in the previous timestep. The
  estimators do not give this rate.

ARTIS uses LTE in the first timesteps. `input.txt` gives the number of these timesteps. It also gives the timesteps
of the grey approximation. In a timestep of the grey approximation, the estimator column `thick` is 1 for an optically
thick cell. ARTIS then uses LTE for that cell in the next timestep. Thus a cell in LTE can have `thick` = 0.

In a cell in LTE, Te, TR, and TJ have the same value, and W is 1. ARTIS gets the populations from the Saha equation and
the Boltzmann equation, and it does not solve the thermal balance. Thus a row with W = 1 and Te = TR = TJ shows a cell
in LTE. The heating columns and the cooling columns do not explain the Te of that cell.

If the option `MULTIBIN_RADFIELD_FIRST_TIMESTEP` has a value, ARTIS also fits a TR and a W to each frequency bin of J
(Shingles et al. 2020). From that timestep, the photoionisation rates use the fit of each bin.

If the option `DETAILED_BF_ESTIMATORS_FIRST_TIMESTEP` has a value, detailed bound-free estimators replace the radiation
field from that timestep. They give the photoionisation rates of the levels that `DETAILED_BF_ESTIMATORS_LEVEL_SELECTED`
selects.

In an ARTIS before 2026-10-18, the options `MULTIBIN_RADFIELD_MODEL_ON` and `DETAILED_BF_ESTIMATORS_ON` turn these two
methods on.

## Ionisation and level populations

ARTIS calculates the ionisation and the level populations of an element in one of two ways:

- **An element with NLTE levels.** ARTIS solves the rate equations of the NLTE levels and the superlevel of each ion
  of the element (Shingles et al. 2020, section 2.3). The rates are the radiative and the collisional rates of the
  bound-bound and the bound-free transitions, and the non-thermal ionisation and excitation.
  `ION_NLEVELS_EXCITED_NLTE` gives the number of excited levels of each ion in the solution. From the timestep
  `NLTE_TIME_DEPENDENT_FIRST_TIMESTEP`, the populations also depend on the populations of the previous timestep. If the
  solution fails, the element gets LTE populations in that cell.
- **An element with no NLTE levels.** The ratio of two ions comes from the balance of the ionisation and the
  recombination. The ionisation rate is the photoionisation and the collisional ionisation of all the levels that ARTIS
  can ionise, plus the non-thermal ionisation. The recombination rate is the radiative recombination at Te.

The option `FORCE_SAHA_ION_BALANCE` selects the elements that keep the ionisation balance of the Saha equation, also in
a cell out of LTE. For an element with NLTE levels, the NLTE solution then gives only the level populations inside each
ion. The rates of ionisation and recombination do not set the ion fractions of such an element.

A **superlevel** holds all the levels of an ion above its NLTE levels. The NLTE solution gives the population of the
superlevel. Inside the superlevel, the level populations follow the Boltzmann distribution at Te. With
`LTEPOP_EXCITATION_USE_TJ`, the Boltzmann distribution uses TJ in place of Te. The levels of an element with no NLTE
levels also use this distribution.

## Non-thermal electrons

The fast leptons come from the radioactive decays and from the interactions of the gamma-ray packets. They ionise and
excite the ions before they heat the gas. ARTIS solves the Spencer-Fano equation for the energy distribution of the
non-thermal electrons in each cell (Spencer & Fano 1954; Kozma & Fransson 1992; Shingles et al. 2020). The solution
gives the fractions of the deposited energy that go into heating, ionisation, and excitation. It also gives the
non-thermal ionisation rates `gamma_NT_<ion>`.

The value `NT_SPENCERFANO` of the option `NT_SCHEME` selects this solution. An older ARTIS has the options `NT_ON` and
`NT_SOLVE_SPENCERFANO` in place of `NT_SCHEME`. SKILL.md gives an example that compares the non-thermal ionisation with
the photoionisation.

## References

- Bulla M., Sim S. A., Kromer M., 2015, "Polarization spectral synthesis for Type Ia supernova explosion models",
  MNRAS, 450, 967-981, <https://doi.org/10.1093/mnras/stv657>, <https://arxiv.org/abs/1503.07002>.
- Kozma C., Fransson C., 1992, "Gamma-ray deposition and nonthermal excitation in supernovae", ApJ, 390, 602-621,
  <https://doi.org/10.1086/171311>.
- Kromer M., Sim S. A., 2009, "Time-dependent three-dimensional spectrum synthesis for Type Ia supernovae", MNRAS, 398,
  1809-1826, <https://doi.org/10.1111/j.1365-2966.2009.15256.x>, <https://arxiv.org/abs/0906.3152>.
- Lucy L. B., 2002, "Monte Carlo transition probabilities", A&A, 384, 725-735,
  <https://doi.org/10.1051/0004-6361:20011756>, <https://arxiv.org/abs/astro-ph/0107377>.
- Lucy L. B., 2003, "Monte Carlo transition probabilities. II.", A&A, 403, 261-275,
  <https://doi.org/10.1051/0004-6361:20030357>, <https://arxiv.org/abs/astro-ph/0303202>.
- Lucy L. B., 2005, "Monte Carlo techniques for time-dependent radiative transfer in 3-D supernovae", A&A, 429, 19-30,
  <https://doi.org/10.1051/0004-6361:20041656>, <https://arxiv.org/abs/astro-ph/0409249>.
- Shingles L. J., Sim S. A., Kromer M., Maguire K., Bulla M., Collins C., Ballance C. P., Michel A. S., Ramsbottom
  C. A., Röpke F. K., Seitenzahl I. R., Tyndall N. B., 2020, "Monte Carlo radiative transfer for the nebular phase of
  Type Ia supernovae", MNRAS, 492, 2029-2043, <https://doi.org/10.1093/mnras/stz3412>,
  <https://arxiv.org/abs/1912.02214>.
- Sim S. A., 2007, "Multidimensional simulations of radiative transfer in Type Ia supernovae", MNRAS, 375, 154-162,
  <https://doi.org/10.1111/j.1365-2966.2006.11271.x>, <https://arxiv.org/abs/astro-ph/0611677>.
- Spencer L. V., Fano U., 1954, "Energy Spectrum Resulting from Electron Slowing Down", Phys. Rev., 93, 1172-1181,
  <https://doi.org/10.1103/PhysRev.93.1172>.
