# The format of `model.txt`

`model.txt` holds the density and the composition of each cell at one time, `t_model_init_days`.
[`at.inputmodel.save_modeldata`](api.md) writes the file, and `at.scan_modeldata` reads it. The file can have zstd
compression, e.g. `model.txt.zst`, which an ARTIS build with libzstd reads directly.

The format has two versions. `sn3d` v2023.10 or later reads version 1. An `sn3d` from before 24 November 2026, e.g. the
release v2026.11.9, cannot read version 2. A 2D spherical model, a 3D spherical model, or a model with a mirror plane
has version 2 only.

`artistools inputmodel makeartismodel --format-version` converts a model between the two versions. The
[ARTIS documentation](https://artis-mcrt.readthedocs.io/en/latest/inputfiles.html#model-txt) gives all the rules that
`sn3d` applies to the file.

## Version 1

The header has these lines:

| Model | Header |
| --- | --- |
| 1D | the number of cells, then `t_model_init_days` |
| 2D cylindrical | `ncoordgridrcyl` and `ncoordgridz` on one line, then `t_model_init_days`, then `vmax_cmps` |
| 3D Cartesian | the number of cells, then `t_model_init_days`, then `vmax_cmps` |

A comment line then gives the names of the columns. Each other comment line comes before the header. The columns start
with this sequence:

1. `inputcellid`. artistools gives the first cell the id 1.
2. The position at `t_model_init_days`: `vel_r_max_kmps` (1D, km/s), `pos_rcyl_mid` and `pos_z_mid` (2D, cm), or
   `pos_x_min`, `pos_y_min`, and `pos_z_min` (3D, cm).
3. The density at `t_model_init_days`: `rho` (2D and 3D, g/cm³), or `logrho`, which is log10 of this density (1D).
4. The mass fractions `X_Fegroup`, `X_Ni56`, `X_Co56`, `X_Fe52`, and `X_Cr48`.
5. `X_Ni57` and `X_Co57`, which are optional.

The other columns come after these columns. `abundances.txt` gives the mass fractions of the elements.

## Version 2

The file starts with the line `format_version 2`. Its header has one key on each line, in any sequence, and the key
`columns` ends the header:

- `coordinates`: `spherical1d`, `cylindrical2d`, `cartesian3d`, `spherical2d`, or `spherical3d`;
- `cells_per_axis` (optional): the number of cells on each axis, in the sequence of the edge lists. For example,
  `5 4 4` gives n_r = 5, n_costheta = 4, and n_phi = 4. A reader stops if a number does not agree with the edges;
- `mirror_plane z=0` (optional): mirror symmetry in the plane z = 0 (see below);
- `t_model_init_days`;
- the cell edges of each axis:
  - `vel_r_edges_kmps`, with `costheta_edges` for a 2D or a 3D spherical model, and `phi_edges_radians` for a 3D
    spherical model;
  - `vel_rcyl_edges_kmps` and `vel_z_edges_kmps`;
  - `vel_x_edges_kmps`, `vel_y_edges_kmps`, and `vel_z_edges_kmps`;
- `cell_line_count` (optional): the number of cell lines. With this key, a reader finds a file that lost lines at its
  end;
- `columns`: `inputcellid`, `rho`, and the other column names.

### The edges

Each list of edges increases, and it has one value more than the number of cells on that axis. A list of r, rcyl,
or phi starts at 0, and the last azimuthal angle is 2π. `costheta_edges` holds the cosine of the polar angle theta from
the +z axis, from -1 to 1. The azimuthal angle is phi = atan2(y, x).

A cylindrical or a Cartesian grid must have cells of equal width from -vmax (0 for rcyl) to vmax.

### The cells

A cell line has no position. The cell id is the index of the cell in the grid of the edges, from 0. The index of the
first axis changes fastest, e.g. `i_r + n_r * (i_costheta + n_costheta * i_phi)`. A cell with no line is empty. A file
needs one cell line or more.

### The mirror plane

`mirror_plane z=0` is for `cylindrical2d`, `spherical2d`, and `spherical3d`. The file then holds the cells with z >= 0,
thus the z edges and `costheta_edges` start at 0. Each cell also fills its mirror cell. Thus its volume and its mass
are two times the values of the half cell.

### The composition

Only the columns `inputcellid` and `rho` are necessary. An absent composition column, e.g. `X_Ni56`, holds zero in each
cell.

`sn3d` stops if one of these files is beside a version 2 model:

- `abundances.txt`, because the mass fraction of an element is the sum of its nuclide columns and of its column
  `X_<element>_otherstable`, e.g. `X_Ni56 + X_Ni58 + X_Ni_otherstable`;
- `Ye.txt`, because the column `Ye` gives the electron fraction.

Each mass fraction is a true mass fraction, because `sn3d` does not normalise the values of a cell.
