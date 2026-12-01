# Using the package

Everything below is live. `SBCI_HCP_DIR=hcp-ya python scripts/tour.py` runs
the single-subject sections, *Loading* through *The kernel maths*, except
*Exporting maps and tables*, and prints the output quoted there (the
Desikan-level coupling comes from `SBCI_HCP_DIR=hcp-ya python
tests/reference/eleventh_list_probe.py`); the
cohort sections quote batch jobs whose output PORTING.md records, and the
notebooks in `notebooks/`, saved with their outputs, hold the paper's three
worked examples and the test-retest and prediction analyses, whose findings
docs/RESULTS.md gives.

## Setup anywhere

```bash
pip install "sbci[plotting] @ git+https://github.com/sbci-brain/SBCI_Toolbox_Python.git"
sbci download hcp-ya --subject 100307 --out hcp-ya   # one real subject's SC and FC, 90 MB, into ./hcp-ya
```

The first download asks you to accept the HCP's data use terms, once a
machine (*Getting the data*, below). Python 3.10 or newer; the plotting extra
is only for figures. Every example below runs on the released HCP Young Adult
subjects but the test-retest one, which needs each day's FC apart (*Functional
connectivity from the HCP's resting state*): `sbci download hcp-ya --out hcp-ya` fetches the tutorial's eleven,
their SC and FC (about 1 GB), `--subject` any one of the 946, and `--all`
every one. The examples read the files that command writes into `./hcp-ya`;
the few paths under `/work`, `/overflow` and `/proj` are the lab's copies, on
the Longleaf cluster, of what is not public (the HCP's own scans, the
pipeline's output), so substitute yours. The `rdk` and `matern` kernels build
the grid's Laplace-Beltrami basis from the bundled white surface, so they need
nothing downloaded (*Storing endpoints, and re-smoothing from them*).

## Setup on Longleaf

**Once:**

```bash
cd ~/sbci && ./scripts/setup_longleaf.sh
```

That loads the Python module, creates the virtualenv on `/work` and installs
the package in editable mode with its development extras.

**Every session:**

```bash
module load python/3.12.4
source /work/users/x/y/xya/sbci-venv/bin/activate
```

**Load the module before activating, every time.** The virtualenv's interpreter
is linked against the module's `libpython3.12.so.1.0`, which is not on the
default library path. Activating without loading gives

```
python: error while loading shared libraries: libpython3.12.so.1.0
```

That is a missing module, not a broken environment. `module load` fixes it
without recreating anything.

`/work` is scratch and is purged, so the environment is disposable by design —
`scripts/setup_longleaf.sh` rebuilds it from nothing. Only the repository is
permanent.

## Data to try it on

The released cohort is described under *Getting the data* below.
On Longleaf the lab's copy of the download is already there:

```
/work/users/x/y/xya/hcp-ya/data/sub-100307_sc.h5     # and the other ten, with manifest.csv
```

Every file passes every validator check. To convert a pipeline run's output,
use `sbci convert` (*From a pipeline run*); older output, `tools/import_legacy.py`.

> Paths under `/work/users/x/y/xya/`, `/overflow/zzhanglab/` and `/hickory/proj/STOR/`
> are the lab's copies on Longleaf of what is not public, to be substituted;
> everything else is literal and copy-pasteable, the released subjects read
> from `./hcp-ya`.

## Getting the data

The structural and functional connectomes of 946 HCP Young Adult subjects,
every one with complete SBCI pipeline output in the lab's copy, are published
on UNC Dataverse: <https://doi.org/10.15139/S3/NDAJYX>, version 1.0, 15
October 2026. Each subject has an SC file that carries its streamline
endpoints, rebuilt on the ico4 grid from the pipeline's output by
`tools/build_hcp_cohort.py`, and an FC file from the HCP's cleaned
resting-state runs, through `tools/build_hcp_fc.py` (*Functional connectivity
from the HCP's resting state*, below). They are in 40 tar archives of at most
50 subjects, SC and FC apart: 47.2 GB of SC and 37.9 GB of FC. The package
ships an index of them, not the data: for every file its archive, where its
bytes start there, its size and SHA-256. So one subject comes as two byte
ranges, about 90 MB, from whichever archives hold it:

```bash
sbci download hcp-ya --out hcp-ya                    # the tutorial's eleven subjects' SC and FC into ./hcp-ya, about 1 GB
sbci download hcp-ya --subject 100307 --out hcp-ya   # sub-100307_sc.h5 and _fc.h5 only; without --out, into the current directory
sbci download hcp-ya --subject 100307 --subject 103010   # any of the 946, as many as named
sbci download hcp-ya --all --out hcp-ya-full         # all 946, 85 GB, into ./hcp-ya-full
sbci download hcp-ya --sc-only                       # one modality only (or --fc-only)
sbci download hcp-ya --list                          # the 946, with sex, age band and size; nothing fetched
```

```python
from sbci.download import fetch_cohort, load_manifest
paths = fetch_cohort(out="hcp-ya")                   # the tutorial's eleven, SC and FC, into ./hcp-ya
paths = fetch_cohort(out="hcp-ya", subjects="all", modalities="sc")   # every SC file, 47 GB
load_manifest()["subjects"][0]                       # subject, sex, age_bin, tutorial, files
```

The tutorial's eleven are sub-100307, the subject the package brief's
acceptance test names, and ten drawn at random from the 946, five women and
five men; the examples below run on them. They are, byte for byte, the files
the lab first released on Google Drive.

The data are the WU-Minn Human Connectome Project's, redistributed under its
[Open Access Data Use Terms](https://www.humanconnectome.org/study/hcp-young-adult/document/wu-minn-hcp-consortium-open-access-data-use-terms).
The first download on a machine shows them in the terminal, word for word as
`DATA_USE.txt` gives them, with that link, and asks you to type `I agree`: a
person accepts them, once a machine. The answer is kept in
`accepted_terms.json` under `$SBCI_CONFIG_DIR` if it is set, else under
`$XDG_CONFIG_HOME/sbci`, else under `~/.config/sbci`, with the SHA-256 of the
words shown, and asked for again only if the terms change. `--accept-terms`
(`accept_terms=True` in Python) is for a script that person has authorized,
on a machine with no terminal, say; the download then says where it recorded
the acceptance. An automated assistant never passes it for a person, but stops
and asks.
Every download writes `DATA_USE.txt` beside the files, with the
acknowledgment a publication must carry and the dataset's citation, and
`manifest.csv`, with each subject's sex and the HCP's open-access age band
(22-25, 26-30, 31-35 or 36+), never an exact age. The terms let derived data
be redistributed only under the same terms, so the dataset has no open
licence such as CC-BY.

Every file is checked against its SHA-256 from the index; a file that fails is
removed and the error says so. A re-run verifies and skips what is present, so
the command is safe to repeat, and a transfer cut part way is taken up where
it stopped. An archive whose files are all wanted, as the tutorial's are or
every archive with `--all`, comes whole as one stream, split into its files as
they pass. Asking only for a modality a cohort does not hold says so instead
of fetching nothing.

Cite the dataset as: Zhang, Zhengwu; Xiang, Yang, 2026, "Continuous structural
and functional connectomes of 946 HCP Young Adult subjects on the fsaverage
ico4 cortical grid", <https://doi.org/10.15139/S3/NDAJYX>, UNC Dataverse, V1.

## Checking a cohort before an analysis

```python
import sbci

cohort = sbci.load_cohort("hcp-ya", table="hcp-ya/manifest.csv", modalities=("sc", "fc"))
print(cohort.summary())
cohort.subjects                      # ['sub-100307', ...], sorted
cohort.paths("sc")                   # one file a subject, in that order: what sbci.reduce takes
cohort.column("sex")                 # a table column, in the same order
cohort.save_report("hcp-ya/qc.tsv")  # one row a subject seen: in or out, and why
```

```bash
sbci cohort hcp-ya --table hcp-ya/manifest.csv --modalities sc,fc --validate --report qc.tsv
```

`load_cohort` is the handoff into the package. It takes the computational
files, named `sub-<id>[_<key>-<value>...]_<sc|fc>.h5` as `sbci download` and
the lab's builders write them -- the prefix, the modality and the extension in
any case, the keys in lowercase as BIDS writes them, with an id that may hold
underscores and hyphens (`sub-NDAR_INV1`, `sub-NDAR_INV-1`) and values that
may hold hyphens (`acq-multi-shell`) -- searching folders with their subfolders and following
symbolic links, so a BIDS-style tree works; a `.h5` file whose name says no
subject and modality is listed in the summary as not read. It takes tables
with a `subject` or BIDS `participant_id` column too, whose ids match with or
without the `sub-` prefix, and a number matches a file's id that differs from
it in leading zeros alone (`1` and `sub-01`), with a warning, when no other id
of that number, in the tables or the files, could be meant: beside `sub-07`
and `sub-007`, a `7` meets neither. Several folders and several tables can be
given, the tables joined on the subject; a table is read as UTF-8, with or
without a BOM, a column with neither a name nor a value (a spreadsheet's trailing
commas) is dropped, and a table with two columns of one name, or with values
under no name, is refused. It returns the subjects that have a usable file of every modality
asked for and a value in every column `require=` names, with their files and
covariates in one order, and a report with a row for every subject seen in
the files or the tables, saying who was left out and why. Cells read as
missing are pandas' defaults -- empty, `NA`, `NaN`, `None` and the like, case
and all, so `none` is a value; `missing="-999"` adds a marker of your own, and
`keep_default_missing=False` reads only yours. A column of numbers is read as
numbers, codes written with a leading zero (`01`) among them, with a warning
when it holds one: `design(..., categorical=[...])` makes such a column a
factor.

Each file's structure is checked as `sbci.load` checks it, without reading its
arrays -- the metadata, every array stored as numbers, the sizes and shapes of
the area, mask and coordinates, every dataset of the endpoint group present, of
one length and not empty; `validate=True`
(`--validate`) reads each file in full and runs every check of `sbci
validate`, the values among them, endpoint indices on the grid included. The
files then have to
agree on how they were made: the kernel, the bandwidth, the normalization, the
nuisance model, the pipeline and container versions and the rest of
`sbci.cohort.SETTINGS`, numbers compared as numbers and the version as its
format (`0.1.0-draft` and `0.1.1` are one format, `0.1`). A cohort that mixes two
ways is refused, naming who differs; `mismatch="exclude"` keeps the subjects
made the most common way -- every setting of every modality together -- and
leaves the rest out, and `mismatch="report"` keeps everyone. A subject's files
have to come from one session: several for one modality, or SC from one visit
and FC from another, are refused until `session=` chooses (`1` matches
`ses-01`), one label for every modality or `{"sc": "1", "fc": "2"}` to pair two
visits on purpose. A mapping names every modality, `None` for the files without
a session label: the HCP's SC has none, and `{"sc": None, "fc": "REST1"}` pairs
it with the first day's FC. A subject whose files are of other sessions only
stays in the report, its reason naming them (`no fc file of session '2', only of
session 1`), and a label no file carries is refused as that, with the report,
which `sbci cohort --report` still writes. `exclude={"sub-01": "motion"}` leaves out subjects on
grounds decided upstream, and the reason stands in the report; a subject left
out so is not held to the one-visit rule either. A file named like another
subject's with a suffix -- `sub-01_old_sc.h5` beside `sub-01_sc.h5`, or
`sub-NDAR_INV1_2_sc.h5` beside `sub-NDAR_INV1_sc.h5` -- could be a copy or a
subject of its own: without a table it is set aside and reported, and a table
that lists it reads it as a subject. A refusal is a
`sbci.cohort.CohortError` that carries the report as far as it was built,
which `sbci cohort --report` writes all the same.

On the lab's 946, in 37 seconds, with two tables of its own, the HCP's
open-access traits and the FC's head motion (on the release, `sbci download
hcp-ya --all --out hcp-ya-full` and then `sbci cohort hcp-ya-full --table
hcp-ya-full/manifest.csv --modalities sc,fc` check the same with sex and age
band, and the traits, with `--require`, come from the HCP's own open-access
table as a second `--table`):

```bash
sbci cohort /work/users/x/y/xya/hcp-ya/full/data /work/users/x/y/xya/hcp-ya/full/fc \
    --table /work/users/x/y/xya/hcp-ya/open_access_traits.csv \
    --table /work/users/x/y/xya/hcp-ya/fc/covariates.csv \
    --modalities sc,fc --require fluid_intelligence_pmat24 --report full.tsv
```

```
946 subjects seen; 943 in the cohort (sc, fc).
  left out, 3: no value for fluid_intelligence_pmat24
  sc files share: ... kernel 'shk', bandwidth 0.005, ...
```

The report carries what is worth a look before deciding who to keep, without
excluding anyone on it: each SC file's streamline count and whether it stores
its endpoints, and each FC file's frames and runs. Among the 946, all store
their endpoints, and 30 have fewer than the four resting-state runs: 8 have
three, 21 two and one a single run.

## Loading

```python
from sbci import ContinuousConnectome

sc = ContinuousConnectome.load("hcp-ya/sub-100307_sc.h5")
```

```
sc                <ContinuousConnectome sc on 5124 vertices>
stored form       (13125126,) float32, the strict upper triangle
area weights      (5124,), sum 327,684
cortex mask       4,685 of 5,124 vertices
```

Connectivity is held as the strict upper triangle in float32 — the form it
takes on disk — and expanded on demand with `.dense()`, which allocates about
105 MB. `load()` validates the metadata and **refuses a file missing any
required key**, rather than defaulting, because a silently defaulted bandwidth
makes two incomparable files look comparable.

Useful attributes: `.data`, `.area`, `.mask`, `.metadata`, `.modality`,
`.n_vertices`.

## Atlases

```python
from sbci import list_atlases, load_atlas

load_atlas("Desikan").n_regions        # 68
load_atlas("Schaefer200").n_regions    # 200
load_atlas("Glasser").n_regions        # 360
```

44 atlases ship inside the package (238 kB), so this needs no download, no
FreeSurfer and no MATLAB; `tools/convert_atlases.py` regenerates them from the
toolkit's files, and the output is committed so no release step needs MATLAB. Short names resolve to the stored names ignoring
case, spaces, hyphens and underscores. `list_atlases()` gives the full set,
which also includes Gordon, Yeo, the PALS-B12 family and CoCoNest at 22 scales.
The grid sets the resolution: Schaefer-900, Schaefer-1000 and CoCoNest-500
come out with 899, 999 and 499 regions, because one parcel of each has no ico4
vertex (Schaefer-900's parcel 494, `7Networks_RH_Vis_44`; Schaefer-1000's
parcel 55, `7Networks_LH_Vis_55`; CoCoNest-500's cluster 5930), and 68 of the
11,822 bundled regions have a single cortical vertex (PORTING.md item 3). The
labels after a lost parcel are renumbered to close the gap, so Schaefer-900's
label 494 is `RH_7Networks_RH_Vis_45`, and CoCoNest's labels never equal its
published cluster ids, which its names carry as `Parcel_<id>`: match regions
by `atlas.names`, not by number.

Label `0` means "no region" — the medial wall, plus anything outside a
partial-coverage atlas. Regions are numbered `1..K` with no gaps, and
`atlas.names[i]` names label `i + 1`.

## `to_atlas` — vertex matrix to region matrix

```python
atlas = load_atlas("Desikan")
mass = sc.to_atlas(atlas, how="mass")   # (68, 68), sums to 1.000000
mean = sc.to_atlas(atlas, how="mean")   # (68, 68), a density
```

`"mass"` sums the area-weighted connectivity crossing each region pair, so the
total is preserved. `"mean"` divides that by the product of the two regions'
areas, giving a density comparable across regions of different size; this
reproduces `parcellate_sc.m`. On the diagonal, where `parcellate_sc.m` leaves
zeros, the mean is over the region's distinct vertex pairs: a vertex paired
with itself has no connectivity and is left out of the denominator, so a
region whose pairs all carry one value returns that value, and a region of a
single vertex, having no pair, gets NaN. FC is aggregated through Fisher-z
automatically, because averaging correlations directly is biased.

![The Desikan region matrix of an HCP Young Adult subject](docs/figures/region_matrix.png)

*`cc.to_atlas("Desikan")` on sub-100307: 68 regions, left hemisphere first,
mass on a log scale.*

## `seed` — one profile

```python
mask = atlas.labels == atlas.region_ids[10]   # one Desikan region
sc.seed(vertex=1234)      # (5124,) — that vertex's density slice
sc.seed(region=mask)      # (5124,) — the area-weighted mean profile of a region's cortical vertices
```

`region=` takes a boolean mask over vertices, such as the one above, or an
`(atlas, name)` pair. Medial-wall
vertices inside the region are left out of the mean, as `to_atlas` leaves
their area out; a region with no cortical vertex is refused. The vertex form
reads its row without materializing the dense matrix.

## `coupling` — structure against function

```python
import sbci

sc = sbci.load("hcp-ya/sub-100307_sc.h5")
fc = sbci.load("hcp-ya/sub-100307_fc.h5")
atlas = sbci.load_atlas("Desikan")

whole = sc.coupling(fc, scope="global")                         # (5124,), mean 0.217
local = sc.coupling(fc, scope="region", labels=atlas.labels)    # (5124,), mean 0.595
regions = sc.coupling(fc, scope="discrete", atlas=atlas)        # (68,), mean 0.365
sc.plot(whole, mesh="fsaverage")
```

`fc` is a functional connectome on the same grid. NaN marks the medial wall
and any vertex whose profile is constant, and in the region form the vertices
of label 0, the cortex the atlas leaves out. Local coupling runs higher than
global because neighbouring vertices inside a region share both structure and
function. `scope="discrete"` is Eq. 8 of the SBCI paper (Cole et al., *Human
Brain Mapping*, 2021): the Pearson correlation of a region's SC and FC
profiles over the other regions, its own entry left out. With `atlas=`, as
above, it gives one value per region from the two atlas matrices, like for
like: FC's mean correlation (`to_atlas` averages it through Fisher-z) against
SC's mean density, `how="mean"`; `discrete_coupling(sc.to_atlas(atlas, how="mean"),
fc.to_atlas(atlas))` gives the same. SC's `to_atlas` default, `"mass"`, grows
with the regions' size, which would then enter the result. Without `atlas=` the
form takes the grid's own matrices, as the MATLAB reference was run. `labels=`
also takes an atlas, or its name.

On the eleven young adults, global coupling averages 0.200 to 0.268 per
subject, within-region coupling 0.595 to 0.679, and the Desikan-level form
0.328 to 0.421 (0.271 to 0.370 with SC's mass, as these pages had it until
October 2026).
The maps agree across subjects (r = 0.53 to 0.71) and follow the gradient
coupling is known for (Vázquez-Rodríguez et al., PNAS 2019; Baum et al., PNAS
2020): 0.30 on average over primary and unimodal sensory and motor regions
against 0.19 over association regions, highest in visual cortex and lowest in
the cingulate and entorhinal cortex (the figure in docs/RESULTS.md). Those studies
measure coupling otherwise and in other samples, so only the ordering
compares, and the entorhinal cortex is where a vertex's FC strength repeats
least between days (`notebooks/reliability.ipynb`), so part of its low coupling
may be noise. Most of the map is shared between people. Pairing one subject's SC with another's FC lowers the
mean only from 0.233 to 0.225, and a subject's own FC fits it better than
another subject's in 60% of pairs, so on eleven subjects individual
differences in coupling are small next to the pattern they share.

Two things worth knowing: **negative FC values are kept**, as the package's
brief asks and the reference does -- on the eleven, 0.5% to 1.7% of a subject's
cortical vertices then have negative coupling, and setting negative FC to zero
instead raises coupling everywhere (0.30 to 0.38 over unimodal regions, 0.19 to
0.30 over association regions) while keeping the map's pattern (r = 0.88 to
0.96 subject by subject) -- and **`discrete_coupling` is
a Pearson correlation over the other regions, not a cosine**, as MATLAB's
`corr2` is (which also counts the zeroed own entry), while global and region
are uncentred cosine similarity.

## `plot` — a surface figure

```python
import matplotlib
matplotlib.use("Agg")          # no display on a cluster node

profile = sc.seed(vertex=1234)
figure = sc.plot(profile / profile.max(), title="vertex 1234")
figure.savefig("seed.png", dpi=150)
```

Four panels, each hemisphere seen laterally and medially, on a surface shaded
by sulcal depth so the folds show through the map, with the medial wall left
flat since it is a cut surface and not cortex (`shading=False` draws the bare
mesh; `threshold=` hides the small values so the shading shows there).
Needs the plotting extra, which `setup_longleaf.sh` installs. Four geometries
are bundled -- inflated (the default), white, pial and sphere -- all in the
grid's vertex order and sharing one face list (`SPEC_QUESTIONS.md` items 11
and 13).

The grid itself has 5124 vertices and draws faceted. For a figure worth
showing, pass `mesh="fsaverage"`: the map is interpolated onto FreeSurfer's
fsaverage surface (163,842 vertices per hemisphere), shaded by FreeSurfer's
own sulcal depth, with the medial wall still flat. The values stay on ico4;
only the drawing is finer. nilearn fetches fsaverage once into
`~/nilearn_data` (do that on a login node if compute nodes have no network);
`mesh="fsaverage5"` (10,242 per hemisphere) ships inside nilearn and needs no
download. The finest mesh takes about a minute per view to render.

```python
figure = sc.plot(profile / profile.max(), mesh="fsaverage")
figure.savefig("seed.png", dpi=200)
```

For a figure to publish, add `engine="pyvista"`: each view is rendered
off-screen through PyVista (VTK) with smooth per-vertex normals, a
three-point light kit and a specular highlight, then laid out in the same
figure with the same colorbar. It needs the `render` extra
(`pip install "sbci[render] @ git+https://github.com/sbci-brain/SBCI_Toolbox_Python.git"`, or `pip install -e ".[render]"` in a
checkout). Four fsaverage views take about ten seconds
on a laptop and about a minute on a cluster node without a display, where
VTK 9.4 or later renders in software by itself (an older VTK there needs its
OSMesa build: `pip install --extra-index-url https://wheels.vtk.org
vtk-osmesa`).

```python
figure = sc.plot(profile / profile.max(), mesh="fsaverage", engine="pyvista")
```

## Exporting maps and tables

```python
import sbci

sc = sbci.load("hcp-ya/sub-100307_sc.h5")
fc = sbci.load("hcp-ya/sub-100307_fc.h5")
profile = sc.seed(region=("Desikan", "LH_precuneus"))
coupling = sc.coupling(fc)

sbci.save_map(profile, "precuneus.dscalar.nii")       # fsLR-32k CIFTI, for Workbench
sbci.save_map(profile, "precuneus.func.gii")          # precuneus.L.func.gii and .R, fsaverage4's order
sbci.save_map({"precuneus": profile, "coupling": coupling}, "sub-100307_maps.csv", atlas="Desikan")

means = sbci.region_means(coupling, "Desikan")        # (68,): area-weighted, over each region's cortex
sbci.save_regions(means, "Desikan", "coupling_desikan.csv", names="coupling")
sbci.save_regions(sc.to_atlas("Desikan"), "Desikan", "sc_desikan.csv")   # 68 x 68, labelled
```

The ending of the name picks the form. A `.dscalar.nii` is CIFTI-2 dense
scalars on fsLR-32k, moved by the operator the exchange file uses: each fsLR
vertex takes the area-weighted mean of the ico4 values covering it. A map
written whole (`mask=None`, nothing missing) keeps its area-weighted mean
exactly; with the medial wall left out, the fsLR vertices along its edge take
the mean of their cortical part, which moves the mean of a map concentrated
beside the wall slightly. A `.func.gii` is written as two GIFTI files, one a
hemisphere (`<stem>.L.func.gii` and `.R.`, or a BIDS name's `hemi-L` set per
hemisphere), in FreeSurfer's fsaverage4 vertex order:
the ico4 grid is fsaverage4, the same vertices and triangles numbered
differently, so the files open on FreeSurfer's own fsaverage4 surfaces, and
FreeSurfer's tools move them to a finer fsaverage, with no interpolation on
the way out. A `.csv` or `.tsv` holds one row per grid vertex: its index,
hemisphere, fsaverage4 index, whether it is cortex, its region in each atlas
given, then the maps. Several maps go in one file, as a dict or as a 2-D
array with `names=`; `Reduction.basis` can be passed as it is.

```bash
module load freesurfer/7.4.1
mri_surf2surf --srcsubject fsaverage4 --sval precuneus.L.func.gii \
    --trgsubject fsaverage --tval lh.precuneus.fsaverage.mgz --hemi lh
```

The medial wall is written as missing, `NaN` in the surface files and an
empty cell in a table, since it carries no connectivity; `mask=None` writes
every vertex. A masked array's masked entries are missing too, and an
infinite value is refused rather than written in one form and dropped in
another; every file is written under a temporary name and moved into place
once complete. `region_means` leaves missing values out and counts cortex
only, as `to_atlas` does, so for SC a region seed averaged over another region
is the `to_atlas(how="mean")` entry for the two -- not for FC, which `to_atlas`
averages through Fisher z pair by pair; for a map of correlations,
`fisher_z=True` averages its values that way. The fsLR move averages, which
suits continuous values; a map of labels keeps its values exactly in the GIFTI
and table forms.

A test's results go out the same way: `result.to_table("sex.csv",
names=[...])` writes one row per component, with its statistic, p-values and
coefficients, and its effect map goes through `save_map`. VERIFICATION.md
(Tier 3) has the checks: FreeSurfer and Workbench read the files back.

## `save` and `sbci validate`

```python
sc.save("sub-copy_sc.h5")
```

```bash
sbci validate sub-copy_sc.h5
```

```
[PASS] readable
[PASS] name
[PASS] metadata
[PASS] grid
[PASS] shapes
[PASS] storage: storage_convention='upper-triangular-float32', stored dtype=float32
[PASS] finite: 0 non-finite entries
[PASS] nonnegativity: 0 negative entries
[PASS] correlation: skipped: only FC holds correlations
[PASS] area: the grid's own vertex areas, sum 327684
[PASS] unit mass: total mass 1
[PASS] mask: medial wall carries 0 of the total
[PASS] endpoints: every endpoint rebuilds within one edge (4.74 degrees) of its stored vertex, at most 2.70; the stored vertex is its triangle's heaviest or nearest corner for ...
```

The checks compare the mask and the areas with the grid's own, exactly, and require the
stored vertex of at least 90% of the endpoints to be its triangle's heaviest or nearest
corner, so weights written on the wrong corners fail. The tutorial subject's corner shares
are not on record here; the SBCI_Toolkit's example subject scores 100.0% (heaviest 97.2%,
nearest 100.0%). `load` refuses metadata outside the format's values (a kernel it does
not know, a bandwidth that is not positive, a key of the other modality), naming the key.

Exit status 0 means every check passed. `save()` validates before writing, so a
run that forgot to record its bandwidth fails without leaving a partial file. A
save is written to a temporary beside its target, `.<name>.<random>.partial`,
and moved onto it whole, so a save killed part-way leaves that temporary and no
half-written file; the exports do the same with `.partial-<random>-<name>`.

## The kernel maths, usable directly

`cc.smooth()` is the high-level route; the functions underneath are usable
directly, here on the reference's own example subject, which comes with the
toolkit (`git clone https://github.com/sbci-brain/SBCI_Toolkit`):

```python
from sbci.smoothing import (
    Endpoints, diffusion_kernel, kappa_candidates, load_eigenpairs, smooth_endpoints,
)

TOOLKIT = "SBCI_Toolkit"   # the clone
lam, U = load_eigenpairs(f"{TOOLKIT}/concon_estimate/EV_LBO_ds_ico4_L.mat", "L")
kappa  = kappa_candidates(lam)[3]
K_L    = diffusion_kernel(lam, U, kappa)
lam_R, U_R = load_eigenpairs(f"{TOOLKIT}/concon_estimate/EV_LBO_ds_ico4_R.mat", "R")
K_R    = diffusion_kernel(lam_R, U_R, kappa)
density = smooth_endpoints(Endpoints.from_matlab(
    f"{TOOLKIT}/example_data/SBCI_Individual_Subject_Outcome/mesh_intersections_ico4.mat"), K_L, K_R)
```

Verified against a MATLAB reference run to single-precision rounding, which is
all the reference itself carries. Takes 4.4 s for both hemispheres.

This is the MATLAB's computation on the MATLAB's basis, which is not
orthonormal on the grid: at this bandwidth about a third of the kernel's weight
is negative and half lies beyond 20 degrees. `smooth(kernel="rdk")` builds the
grid's own basis instead (`sbci.smoothing.laplace_beltrami_basis`) and scales
each kernel column to unit mass (`sbci.smoothing.kernel_matrices`).

![The spherical kernel at two bandwidths](docs/figures/spherical_kernel.png)

*The kernel `smooth(kernel="shk")` applies, relative to its peak, at the
released bandwidth and at twice it, with the cutoff beyond which it is zero.*

## Storing endpoints, and re-smoothing from them

A structural file can carry the streamline endpoints it was built from, in an
optional `/endpoints` group. Without them a connectome is a finished product;
with them it can be re-smoothed at another bandwidth or with another kernel.
The released subjects carry theirs (803,741 streamlines for `sub-100307`), so
`sbci.load("hcp-ya/sub-100307_sc.h5").smooth(kernel="shk", mask_medial_wall=True)`
re-smooths a real subject and gives back the stored connectome at
r = 1.0000000.

The endpoints come from the pipeline's output, which writes two sets, and only
one belongs with the pipeline's smoothed connectome.
`mesh_intersections_ico4.mat` holds the unsnapped intersections mapped onto
the grid; the connectome is smoothed from the snapped streamlines
(`snapped_fibers.npz`) placed on the subject's registered sphere, and
`Endpoints.from_snapped` builds those. This is how `tools/build_hcp_cohort.py`
built the released files, from the lab's copy of the subjects' pipeline
output:

```python
import numpy as np
from sbci import ContinuousConnectome
from sbci.smoothing import Endpoints
from convert_surfaces import read_vtk_polydata    # tools/, on the path

P = "/overflow/zzhanglab/encore_project/encore_paper_code/prediction_subs/100307"
# FreeSurfer's registered spheres, one vertex per native vertex, stored in RAS;
# negating x and y puts them in the grid's frame
flip = np.array([-1.0, -1.0, 1.0])
lh, _ = read_vtk_polydata(f"{P}/lh_sphere_freesurfer_reg.vtk")
rh, _ = read_vtk_polydata(f"{P}/rh_sphere_freesurfer_reg.vtk")
ends = Endpoints.from_snapped(f"{P}/snapped_fibers.npz", lh * flip, rh * flip)
ends.n_streamlines                       # 803741, the released file's own
```

Those are the endpoints `sub-100307_sc.h5` stores: the same vertices and
triangles, and barycentric positions equal to float32 rounding. Endpoints read
from `mesh_intersections_ico4.mat` instead would not re-smooth to the
pipeline's connectome (`Endpoints.from_matlab` reads them; PORTING.md item 6
has the measurement).

On sub-100307 the endpoints take the file from **28.0 MB to 50.2 MB**. The
group is optional, so a file without it is still valid -- it simply raises
when you try to re-smooth.

```python
back = ContinuousConnectome.load("hcp-ya/sub-100307_sc.h5")
back.has_endpoints                      # True
back.endpoints.n_streamlines            # 803741
back.endpoints.has_positions            # True: barycentric positions too

resmoothed = back.smooth(kernel="rdk")  # builds the grid's basis, once a session
resmoothed.metadata["kernel"]           # 'rdk'
resmoothed.metadata["bandwidth"]        # 5.5 (mm), where rdk smooths at shk's scale
```

Six seconds on a login node with the toolkit's basis, measured before item 42
of PORTING.md; the first `rdk` or `matern` smoothing of a session also builds
the grid's basis, 10 to 24 s for both hemispheres on one core of a Mac. The
result is a new `ContinuousConnectome` normalized to unit mass,
carrying the same endpoints, so it can be re-smoothed again at a different
bandwidth.

`kernel="matern"` takes its smoothness as well, `nu=` (3 when not given, the
reference script's value; it names 1, 2 and 3). The result records it as
`nu`, and `sbci.load_cohort` tells Matern files at different `nu` apart,
reading one written before `nu` was recorded as 3.

**The Laplace-Beltrami basis** is built on the grid itself: the cotangent
Laplacian of the bundled ico4 white surface (fsaverage's white surface averaged
over each grid vertex), on its intrinsic Delaunay triangulation, with its lumped
vertex areas, solved in full (2,562 modes a hemisphere) and orthonormal under
those areas. `sbci.smoothing.laplace_beltrami_basis("L")` returns it. Building it
takes under half a minute for both hemispheres on one core, once a session;
nothing is downloaded.

The SBCI_Toolkit's `EV_LBO_ds_ico4_{L,R}.mat`, which the MATLAB used, are the
first 2,562 eigenvectors of fsaverage's white surface at ico6, sampled at the ico4
vertices and given unit Euclidean length: not orthonormal on the grid, so the
kernel they make is signed and non-local. `sbci basis` still fetches them,
`find_basis()` finds them (checking their SHA-256), and `eigenpairs=` takes their
folder, for comparisons with the MATLAB; `smooth()` warns that the kernel they
make is signed.

**Is it correct?** On the MATLAB's own basis, with the step that corrects it
taken back out (the column scaling), `smooth(kernel="rdk")` reproduced MATLAB's
`reference_density.mat` to **3.14 float32-eps**, correlation 0.99999999999994,
and `kappa_candidates()` picks the MATLAB's bandwidth to within 5.0e-08 (PORTING.md
item 24). `tests/test_matlab_reference.py` puts the MATLAB's basis and step back
itself and holds both within 10 float32-eps; those figures predate item 42 of
PORTING.md, and re-running Tier 4 gives today's. The default bandwidth is no
longer the MATLAB's: `DEFAULT_KAPPA`, 5.5 mm for rdk and 5.2 mm for matern, where
each kernel averages over as many vertices as shk does at 0.005 (K_eff 306 and
299 against 302.7).

`kernel="shk"`, the default, reproduces `c3_main` at **r = 1.000000** at full
scale on the tutorial subject, with the scale factor at 1.000000 and nothing fitted
(0.998591 with the closed-form series, `quantized=False`), but for one vertex
per hemisphere: the binary never writes the grid's south pole, in the left
fusiform and the right inferior temporal cortex, and the package does. So
connectomes the pipeline's `c3_main` made are empty there and the package's are
not, a difference of 0.072% of the tutorial subject's mass. The kernel is not
the heat kernel its name suggests: `concon` compounds a `(2l+1)` weight with a
normalized spherical harmonic, giving `(2l+1)^(3/2)`, and it has compact
support at about `2.9*sqrt(sigma)` radians. The amplitude offset the closed
form carries, 0.14%, is the binary's lookup-table quantization, and the tables
are now reproduced; what remains, 6e-6 relative, is the binary's single-precision
read of its positions and its harmonics library's six-digit constants, with which
put back the two agree to machine precision (PORTING.md item 6). On one core of a Mac,
`smooth()` of a synthetic subject of 800,000 streamlines took 9 to 25 s and about 1.1 GB
at its peak; PORTING.md item 6 has 15 s on Longleaf for the tutorial subject's 803,741.

`smooth()` zeroes the medial wall by default, as every released file was made, so
a file saved straight from it passes all thirteen `sbci validate` checks
(SPEC_QUESTIONS.md item 14). The mask does not drop the streamlines that end on
the wall: the part of their kernels that reaches the cortex stays -- with `shk`
at 0.005, about a third of an end's mass at the wall's edge, and almost none deep
inside it. `mask_medial_wall=False` keeps what the kernel put on the wall, as both
references do. `progress=lambda done, total: ...` watches a run.

The kernel is evaluated the way `c3_main` evaluates it: through two
truncation-indexed lookup tables (10^5 harmonic samples, 10^6 kernel samples),
which is what removes the closed form's amplitude offset against the
binary. `spherical_heat_kernel(..., quantized=False)` gives the closed-form
series the tables approximate. Only the ~31 vertices inside the 12.2-degree
cutoff are visited per endpoint, found with a KD-tree.

![Smoothing, from endpoints to a comparable map](docs/figures/smoothing_power.png)

*Why the density and not the counts: the far ends of the streamlines touching
vertex 1234 (blue dots) in two random halves of sub-100307's 803,741
streamlines and in the whole set, and the smoothed density of the same vertex
from each. Only 32 and 26 streamlines touch the vertex in the two halves, so
their raw counts agree across the cortex at r = 0.41; smoothed they agree at
r = 0.99, where the same vertex in the other ten subjects agrees with this
one's at r = 0.54 to 0.80.*

## Reducing a cohort to a handful of numbers

A connectome is thirteen million numbers. FPCA finds a small set of surface
functions shared across the cohort, so each subject becomes a short score
vector suitable for regression or classification.

```python
import sbci
from sbci import ContinuousConnectome

paths = sbci.load_cohort("hcp-ya").paths("sc")   # the eleven's SC files, downloaded above
subjects = [ContinuousConnectome.load(p) for p in paths]
result = sbci.reduce(subjects, rank=20)

result.basis            # (5124, 20)  the shared functions
result.scores           # (n_subjects, 20)  one row per subject
result.explained[-1]    # fraction of the cohort's norm captured; squared, of its sum of squares
result.reconstruct(0)   # subject 1 rebuilt from its 20 numbers
```

Score new subjects against an existing basis with
`sbci.project(result, held_out)`, which is how a test-retest or held-out set
is handled. It takes what `reduce` takes -- connectomes, their `.h5` files or
their dense matrices -- and reads one subject at a time. It scores a subject
exactly as the fit scored the
training subjects, so projecting the training cohort returns `result.scores`
to rounding: the fit records the scores of the vectors it returns. (The
MATLAB reference keeps each component's scores from the vector before its
last update, which on real cohorts put them about 2% of the largest score
from the returned vectors' own; PORTING.md item 17.)
The MATLAB `ConConSmooth.smooth` projects differently, by a least-squares fit
over the lower triangle with the diagonal, which weighs the diagonal
differently and comes out smaller by the factor 1/(1 + Σ_i ψ_k(i)⁴): two
thirds on a two-vertex toy, 0.04% on a smooth ico4 component (PORTING.md
items 5 and 8). A single connectome is allowed and gives its own rank-K
separable approximation:

```python
sc.reduce(rank=10)
```

Three things to know:

- **The fit is a local optimum, and the start is fixed.** Each component
  begins from a random vector, as in the reference; `seed=0` by default, so a
  run repeats exactly, and `seed=None` draws afresh. In the synthetic checks
  of PORTING.md item 5 twelve seeds agree on the first three components and
  differ in the fourth,
  and about one start in fifteen misses a component the others find; with
  more anatomical variation it can miss the largest component altogether
  (PORTING.md item 5). `candidates=6` starts each component from the six
  leading eigenvectors of the mode-1 Gram matrix and keeps the largest, at
  about three times the cost. If a component matters, check that a second
  seed or `candidates=6` reproduces it, and read `explained` before trusting
  a rank.
- **`alpha` is a roughness penalty with a turning point.** Components are
  chosen by largest *magnitude* eigenvalue and the penalty enters negatively,
  so once it outweighs the data the fit returns the *roughest* direction
  instead of the smoothest and explains almost nothing. The default of `1e-10`
  is far below that; if you raise it, check `explained` has not collapsed.
- **This is a batch job on the full grid.** Each component involves several
  5124 x 5124 products; budget tens of GB and start with a small `rank` and
  `max_outer`.

## Testing scores against a covariate

A covariate is one value a subject, in the order of the scores' rows, which
is the order of the files the fit was given. `load_cohort` gives the files and
the table's columns in one order; for the eleven the table is the manifest,
with each subject's sex and age band.

```python
import csv
import numpy as np
import sbci

cohort = sbci.load_cohort("hcp-ya", table="hcp-ya/manifest.csv")   # the eleven, with sex and age band
reduction = sbci.reduce(cohort.paths("sc"), rank=20)               # scores in cohort.subjects' order
female = (cohort.column("sex") == "F").astype(float)
test = sbci.stats.local_test(reduction.scores, female)

test.significant(0.05)                   # which components carry an association
test.adjusted                            # Benjamini-Hochberg p-values
test.effect_map(reduction, alpha=0.05)   # what the significant components carry, per vertex

restricted = {f"sub-{r['Subject']}": r["Family_ID"] for r in csv.DictReader(open("RESTRICTED.csv"))}
families = [restricted[s] for s in cohort.subjects]                # one family label a subject
related = sbci.stats.local_test(reduction.scores, female, groups=families)
```

Family membership is restricted HCP data, granted separately under its own
data use agreement: `RESTRICTED.csv` stands for your own copy of the HCP's
restricted table, which the package does not ship, and the labels stay out of
files you share. Eleven subjects are enough to run the calls, not to answer a
question; the 943 below are the young adults of *The cohort, end to end*.

Pass `method="bonferroni"` to bound the chance of any false positive rather
than the false-discovery rate, or `permutations=5000` to drop the Gaussian
assumption. `effect_map` pushes the fitted coefficients back through the
basis and sums over one endpoint, giving one value per vertex -- it describes
where the significant components put the fitted effect, which can differ from
where a test at each vertex finds it (docs/RESULTS.md has a case: sex in the
young adults); the p-values belong to the components, not to individual
vertices.

**Named designs, contrasts and intervals.** `sbci.stats.design` builds the
design from named covariates, text coded as factors against a reference
level, so that a hypothesis can be written by name; every result carries the
tested estimates with standard errors, confidence intervals and an effect
size. Covariates can stay in their own units, a raw streamline count among
them: the fit, the errors and the test are computed from the design with its
columns scaled to unit length, so rescaling a covariate rescales its own
coefficient and error and changes nothing else. Text is a factor whatever it
reads as, codes `"01"` and `"02"` included, and `categorical=` makes numbers
one; levels go in their natural order, 2 before 10. Without an intercept,
`design(..., intercept=False)` codes the first factor with a column for every
level, as R's `~ 0 + site` does.

The design below is docs/RESULTS.md's, with names. Fluid intelligence is not
in the manifest: it is `PMAT24_A_CR` in the HCP's open-access table, which you
get from the HCP (`unrestricted.csv` below; the package does not ship it). The
streamline count is in each file's metadata, the age band enters as its
midpoint or as a factor, and head size is FreeSurfer's estimated intracranial
volume, `EstimatedTotalIntraCranialVol` in each subject's
`T1w/<id>/stats/aseg.stats` among the HCP's open-access data.

```python
from sbci.stats import design

open_access = {f"sub-{r['Subject']}": r for r in csv.DictReader(open("unrestricted.csv"))}
score = np.array([float(open_access[s]["PMAT24_A_CR"]) for s in cohort.subjects])  # fluid intelligence
band = cohort.column("age_bin")                                   # "22-25", "26-30", "31-35" or "36+"
midpoint = np.array([{"22-25": 23.5, "26-30": 28, "31-35": 33, "36+": 37}[b] for b in band])
count = np.array([sbci.load(p).metadata["streamline_count"] for p in cohort.paths("sc")]) / 1e6
volume = ...                                                      # intracranial volume, litres, from aseg.stats

d = design({"fluid_intelligence": score, "female": female, "age_band": midpoint, "streamlines": count,
            "intracranial_volume": volume})
sex = sbci.local_test(reduction.scores, d, terms=["female"], groups=families)
sex.estimate[:, 0]                # the sex coefficient, component by component
low, high = sex.interval(0.95)    # its 95% interval, cluster-robust with groups=
sex.partial_r2                    # the share of the residual the tested part explains
sex.to_table("sex.csv")           # all of it, one row a component, named by the design

banded = design(
    {"fluid_intelligence": score, "female": female, "streamlines": count, "age_band": band,
     "intracranial_volume": volume},
    reference={"age_band": "22-25"},
)
sbci.local_test(reduction.scores, banded, terms=["age_band"], groups=families)   # every band against 22-25 at once
sbci.local_test(reduction.scores, banded, groups=families,
                contrast={"age_band[31-35]": 1, "age_band[26-30]": -1})        # two levels
```

`tests/reference/inference_probe.py` rebuilds docs/RESULTS.md's test of the
943 young adults with this named design and gets the index-based call's
statistics bit for bit; docs/RESULTS.md reports what the test finds. Components
are counted from 1 in these pages, as in docs/RESULTS.md and the figures; the
code counts from 0, as `significant()` and `to_table()` do, so component 3 is
column 2 of `reduction.scores`. A level that holds few subjects -- the 36+ band
holds 9 of the 943 -- gives a test on few degrees of freedom: in simulated
cohorts of this shape about 6 for the 36+ band against another, which warns, and
20 to 47 for the bands jointly. Merge 36+ into 31-35, or enter the band by its
midpoint. The intervals agree with statsmodels' to 1e-9 (cluster-robust ones
with `vcov="CR1"`) and with clubSandwich's (CR2) to 1e-10, as do a contrast's
estimate and error, and the F tests of contrasts to 1e-8
(`tests/test_stats_design.py`, `tests/test_stats.py`).

**Vertex by vertex.** The columns of `scores` need not be components. Given
each subject's value at every vertex -- the strength of its connectivity, a
coupling map -- `local_test` tests each vertex and corrects across them all,
and its estimate is the effect at each vertex. That is another question from
the component test's: where on the cortex the covariate shows, vertex by
vertex, rather than which of the connectome's leading directions carries it.
Its p-values do belong to vertices, where an effect map only describes where a
significant component's fitted effect lies.

```python
def strength(path):
    connectome = sbci.load(path)
    return connectome.dense(np.float64) @ connectome.area

maps = np.vstack([strength(path) for path in cohort.paths("sc")])   # (n_subjects, 5124)
sex = sbci.local_test(maps, d, terms=["female"], groups=families)
sbci.save_map({"estimate": sex.estimate[:, 0], "adjusted": sex.adjusted}, "sex.dscalar.nii")
sex.to_table("sex_strength.csv", index="vertex")
```

docs/RESULTS.md reports what this finds on the 943 young adults, with the
covariates in the model and without them.

**Related subjects.** The test assumes the subjects are independent. Twins
and siblings are not, and a cohort with families in it, such as the HCP Young
Adults, gives p-values that are too small. With `groups=`, one label per
subject (its family), the standard errors are cluster-robust, which allows any
dependence inside a family: by default Bell and McCaffrey's CR2, tested on the
hypothesis's own degrees of freedom (Bell and McCaffrey's for one row,
Pustejovsky and Tipton's HTZ test for several), as R's clubSandwich computes
them, agreeing with it to 1e-10. Those degrees of freedom, `result.df`, follow how
many families the tested covariate varies across: in simulated cohorts shaped
like the 943, sex or a trait gets about 200 and the 36+ age band about 6. A test
on fewer than 30 warns, and a covariate only one family carries is refused.
Families can be of any size, and a subject with no relative in the cohort is a
family of one. In simulated cohorts with no association, families of one to four
sharing both the covariate and the scores, a test at 0.05 that ignores the
families rejects 16% to 17% of the time; with them as clusters, 5.5% with 20
families, 5.2% with 50 and 100, and 5.4% with 400. `vcov="CR1"`, the plain
sandwich on `G - 1` degrees of freedom (statsmodels' `cov_type="cluster"` to
1e-9, which docs/RESULTS.md used), rejects 9.7%, 6.7%, 6.0% and 5.6% there, and
27% when only 3 of 400 families carry the covariate (`tools/clustered_null.py`;
PORTING.md item 42).
`permutations=` with `groups=` is refused: shuffling subjects between
families of different make-up, twins against siblings, is not exchangeable.

**Read this one more sceptically than the rest.** The ported methods are
checked against MATLAB runs of the original, and README.md's table says what
every part is checked against. There is no reference implementation for local
inference -- the FPCA repository contains none -- so
the choice of test is mine. It is verified against `scipy.stats` and against
the properties the procedures are defined by, but it has not been blessed by
anyone who wrote the method. See PORTING.md item 5.

## How far it repeats: test-retest

Three pieces measure it, and `notebooks/reliability.ipynb` puts them to work
on a hundred young adults.

```python
import numpy as np
import sbci
from sbci.stats import icc, identification

day1 = sbci.load_cohort(folder, modalities="fc", session="REST1")
day2 = sbci.load_cohort(folder, modalities="fc", session="REST2")
assert day1.subjects == day2.subjects        # one subject order for both days

cortex = sbci.atlas.cortex_mask()
rows, cols = np.triu_indices(cortex.size, 1)
pairs = np.flatnonzero(cortex[rows] & cortex[cols])   # the cortical vertex pairs
first = np.vstack([sbci.load(p).data[pairs] for p in day1.paths("fc")])
second = np.vstack([sbci.load(p).data[pairs] for p in day2.paths("fc")])

found = identification(first, second)
found.accuracy                  # (day 1 to 2, day 2 to 1): the share whose other day is their own
100 * (found.within - found.between)   # differential identifiability, as Amico and Goni scale it
icc([first[:, :5000], second[:, :5000]])   # ICC(2,1) feature by feature; kind="consistency" for (3,1)
```

`identification` correlates every subject's first session with every
subject's second and asks whether each one's own is the closest (Finn et al.,
2015). It sums in float64 a block of features at a time, so the float32 that
connectomes are stored in is read as it is: a hundred subjects' 11 million
cortical pairs are 4.4 GB a day. `icc` takes `(k, n_subjects, n_features)`, or
a list of `k` arrays, and gives `NaN` where a feature is missing or does not
vary.

SC is scanned once, but its streamlines can be split: `endpoints.take(mask)`
keeps the streamlines a boolean mask or a list of indices picks, with their
continuous positions, and each half smooths as a whole subject does.

```python
from sbci.connectome import ContinuousConnectome

sc = sbci.load("hcp-ya/sub-100307_sc.h5")
count = sc.endpoints.n_streamlines
half = np.random.default_rng(0).permutation(count) < count // 2   # a mask, True for half
halves = [
    ContinuousConnectome(sc.data, sc.area, sc.mask, sc.metadata, endpoints=sc.endpoints.take(keep))
    .smooth(kernel="shk", bandwidth=0.005, mask_medial_wall=True)
    for keep in (half, ~half)
]
```

That measures what the finite number of streamlines costs, not a rescan: the
two halves share the scan, the tractography and the registration, and each
holds half the streamlines. So a half's agreement, carried to the whole set by
the Spearman-Brown formula, `2r / (1 + r)`, is an upper bound on what a rescan
would show; a half's own is not.

docs/RESULTS.md gives what the notebook finds with them.

## Predicting from component scores

Component scores are features for a model, and everything a model learns from
the data -- the basis and the mean it is centred on, as well as the scaling and
the penalty -- has to be learned without the subjects it is tested on, with
twins and siblings kept on one side of every split:

```python
for train, test in folds:                       # whole families in each fold
    fitted = sbci.reduce([files[i] for i in train], rank=15)
    x_train = sbci.project(fitted, [files[i] for i in train])
    x_test = sbci.project(fitted, [files[i] for i in test])
    ...                                         # scale, tune and fit on x_train only
```

`notebooks/prediction.ipynb` does it for sex and fluid intelligence on 300
young adults, scoring each fold on its own, and docs/RESULTS.md gives what it
finds.

## Aligning a cohort

ENCORE warps each subject's two spherical surfaces so that their connectivity
profiles line up, then reports the template and the per-subject warps.

```python
import sbci
from sbci import ContinuousConnectome

paths = sbci.load_cohort("hcp-ya").paths("sc")   # SC only: FC is no density to align
subjects = [ContinuousConnectome.load(p) for p in paths]
result = sbci.align(subjects, order=6, max_iterations=50)

result.template          # the Karcher median, as a square-root density
result.aligned[0]        # subject 1 warped onto it
result.costs             # final cost per subject
result.warps[0].save("sub-001_warp.npz")
```

**How it is used.** `align` registers every connectome in the list onto one
template and hands back the warps and the warped connectomes. With no
`template=`, which is the default, it estimates the template first: the
Karcher median of the subjects' square-root densities (Weiszfeld steps from
the subject nearest the mean until the mean direction to the subjects is
shorter than 0.005 rad, `template_tolerance`, at most 100,
`template_iterations`), so that no subject is the reference and every subject
moves. That is the cohort study's setting. The stopping length is absolute: it
leaves the template 0.0047 rad from the median of the eleven released
subjects, and relatively further from it on a cohort whose subjects sit nearer
their median. Of two subjects, every point between
them is a median, and the template is the one halfway, their normalized sum,
whichever is listed first (until October 2026 it was a fifth of the way from
the one rounding put nearer their mean). To register one
subject onto another, pass `template=` the fixed subject's connectome: it
stays where it is, and the connectomes in the list move onto it. Pass a
square-root density of unit mass, an earlier run's `result.template`, to
bring a new subject onto a cohort's template without re-estimating it. A
given template needs no second connectome in the list.

```python
pair = sbci.align([moving], template=fixed)                  # moving onto fixed; fixed stays as it is
pair.aligned[0]                                              # moving's density, warped onto fixed
pair.warps[0]                                                # the warp that took it there
new = sbci.align([late_subject], template=result.template)   # onto an earlier run's template
```

**This is a batch job.** On the ico4 grid each iteration multiplies 5124 x 5124
matrices several times over; budget tens of GB of memory and hours for a
cohort, and start with a small `max_iterations` to see the cost falling. A GPU
takes one registration from 85 s to 7 s (*Running the alignments on a GPU*).

`result.traces` holds each subject's cost before registration and after every
accepted step. `result.aligned` comes back a little short of its mass, as the
reference's does: the mass a warp interpolates onto the diagonal, which a
connectome does not carry, is dropped rather than given back, 0.34% and 0.49%
for two released subjects after ten steps (PORTING.md item 38).

Four things to know before trusting the numbers:

- **Five errors in the reference are corrected.** Its Legendre derivative
  recurrence has a wrong m = 0 term, which leaves the tangent basis fields
  right but makes the divergence of every zonal field up to twice too large,
  and the registration gradient uses it; its transported square-root density
  is normalized before its diagonal is zeroed, so the cost is evaluated on
  vectors 0.02% to 0.2% short of unit norm; its finite-difference Jacobian of
  the identity warp is 0.9965 rather than 1, so the aligned density loses
  0.7% of its mass (once, when the final warp is applied); it accepts a warp
  that folds the mesh whenever the cost falls; and it composes each step
  after the warp, where its gradient assumes the step comes first, so the
  descent slows as the warp grows: a known 20-degree turn of a real subject
  was left 1.30 degrees from the truth that way, 0.56 composed as the
  gradient assumes. The port fixes the five, with no switch back; PORTING.md
  items 4, 8, 9 and 21 have the sizes.
- **The bundled grid is rotated first.** The Jacobian is built in `(theta, phi)`
  coordinates and closes with a factor of `sin(theta)`, so a vertex on the
  coordinate axis gets a Jacobian of exactly zero and loses its whole row and
  column. The ico4 grid has four such vertices, so `align()` rotates the mesh
  clear of them -- a change of coordinates and nothing else -- and so it does
  a grid you supply with a vertex on the axis or within 0.001 of it (in
  `sin(theta)`), where the Jacobian is unreliable too. Every warp records the
  rotation, which `migrate_warp` needs to place it, and a digest of its grid,
  by which `migrate_warp` refuses a warp of any grid but the bundled sphere; a
  grid you rotated yourself needs `grid_rotations=` saying so, or its warps are
  refused there, where until October 2026 they landed that far off (up to 17
  degrees, the bundled sphere's own rotation).
- **`delta` defaults to 1e-5, not the reference's 1e-10.** A central difference
  at 1e-10 loses six of sixteen digits; the reference's own derivative moves by
  2% of its range between adjacent step sizes. Pass `delta=1e-10` to reproduce
  the reference's conditioning exactly. PORTING.md item 4 has the measurements.
- **A step that fails is halved, not fatal.** The reference moves by a fixed
  length and stops the first time the cost does not fall, which on two similar
  subjects is the first step: it returns the identity having done nothing. The
  port halves the step up to `backtracks=4` times first. On the known
  one-degree deformation of the synthetic subject in PORTING.md item 7 it
  undoes 59% with `order=15`, the basis the deformation was drawn in, and an
  eighth at the default order, 6, where `backtracks=0`, which stops at the
  first failed step as the reference does, undoes none
  (`tests/reference/known_warp_probe.py`, PORTING.md item 27).

## Aligning by endpoints (ConSEAL)
ENCORE moves a smoothed density. ConSEAL moves the streamline endpoints
themselves: each endpoint rides along with the warped triangle it fell in, the
density is re-smoothed from where the endpoints now sit, and nothing is ever
resampled. It needs files that store the endpoints with their barycentric
positions (`cc.endpoints.has_positions`), as the released subjects do;
*Storing endpoints, and re-smoothing from them* says how to build them from
the pipeline's output.
```python
import sbci
paths = sbci.load_cohort("hcp-ya").paths("sc")  # the SC files carry the endpoints
subjects = [sbci.load(p) for p in paths]
result = sbci.endpoints_align(subjects)        # the paper's step and threshold, its code's cap and width
result.template                               # Karcher median, a square-root density
result.costs[0]                               # the cost trace of subject 1
result.warps[0].save("sub-001_conseal_warp.npz")
aligned = result.aligned_endpoints(0)         # an Endpoints object: re-smooth it, count it
```
It is used the same way as `align`. With no `template=`, the default, it
estimates the Karcher median of the subjects' square-root densities first
(up to 100 Weiszfeld steps) and registers every subject onto it. Estimating
it holds every subject's square-root density at once, 210 MB a subject on
ico4, so 50 subjects need some 10 GB; where that is too much, estimate the
template once where it fits, save the array, and register each subject in a
job of its own with `template=` that array, which then holds the template and
the arrays of that one subject. To register
one subject onto another, pass `template=` the fixed subject's connectome: it
stays where it is, and the subjects in the list move onto it. `template=` a
square-root density array registers onto that: an earlier run's
`result.template`, or the normalized mean of the subjects' square-root
densities, which the caveat below on the median explains when to prefer. The
first block below builds that mean with the kernel `endpoints_align` uses by
default (with another `sigma=` or `kernel_degree=`, build it with those); the
second registers one subject onto another.

```python
import numpy as np
from sbci.conseal import DEFAULT_KERNEL_DEGREE, DEFAULT_SIGMA, HeatKernelBuilder, default_grids

lh, rh = default_grids()                                      # the grids endpoints_align works on
kernel = HeatKernelBuilder(lh, rh, DEFAULT_KERNEL_DEGREE).compute(DEFAULT_SIGMA, derivative=False)
mean = sum(sbci.EndpointConnectome.from_endpoints(cc.endpoints, lh, rh).q_transform(kernel)
           for cc in subjects)                                # the subjects' square-root densities, added
mean /= np.sqrt((mean**2).sum())                              # its squares sum to 1, as template= requires
onto_mean = sbci.endpoints_align(subjects, template=mean)
```

```python
pair = sbci.endpoints_align([moving], template=fixed)         # moving onto fixed; fixed stays as it is
moving.endpoints = pair.aligned_endpoints(0)                  # moving's endpoints in fixed's frame
aligned = moving.smooth(kernel="shk", mask_medial_wall=True)  # and its connectome there
```

Two of the released subjects will do to see it run:
`sbci.endpoints_align([sbci.load(a), sbci.load(b)], max_iterations=5)` with
two of the released SC files takes a few minutes on four cores, and both costs
fall at every step.
**This is a batch job too**, though a lighter one: ConSEAL's heat kernel at
the default bandwidth has 32 nonzeros per row on ico4, about the 31 the `shk`
smoother visits, so an iteration costs seconds per 100,000 streamlines rather
than minutes: about 12 seconds for a whole subject of 803,741 streamlines on
eight cores of an AMD EPYC 75F3 at the public code's bandwidth, four fifths of
it locating the moved endpoints on the grid again (PORTING.md item 19). That
search ran on one core until item 36 shared it among the cores, with the same
bits: a whole registration now takes about half the time on eight cores, 7 to
8 s an iteration on an AMD EPYC 7702 and about 5 on an EPYC 9654. It takes the
cores the job may use, at most eight, and no more than `SBCI_THREADS` says, or
`OMP_NUM_THREADS` when that is unset. Real subjects take more iterations than
the known warps item 19 undid in 76 to 155: 148 whole registrations at the
defaults, onto a template or onto one subject, took 49 to 489 iterations, 11
minutes to 3.5 hours on eight cores before item 36; `max_iterations` caps it.
A registration holds up to 4.6 GiB, so a cohort runs well as one registration
a task. A V100 takes an iteration in about 1.2 s, with the CPU's iterations
and its costs to six decimals (*Running the alignments on a GPU*). Seven things
to know:
- **The defaults are the paper's step and threshold, with the iteration cap
  and kernel width of the authors' code.** Step 0.1 and threshold 1e-6, as
  the paper states; up to 1000 iterations, with no clamp and no smoothing of
  the velocity field, as its experiments ran in the authors' fork (since 7
  October 2026); and since 11 October a heat-kernel bandwidth of 0.0027, at
  which this kernel is as narrow as the one the fork computes at the paper's
  0.005, with a cap on the threshold, below. On 24 known warps of
  sub-100307 the package now undoes 98.9%, the closest of every method on 18
  of them and tied with the closest on the six largest, where the
  paper's settings at the public code's bandwidth undid 94.3% and the paper's
  own code 95.8% (PORTING.md item 19, *The default*). Until 7 October the
  defaults were the public code's -- step 0.05, up to 100 iterations,
  threshold 1e-4, a cap of 0.2 on the gradient's norm (a step of at most 0.01
  radians), 5% Laplacian smoothing every step, bandwidth 0.005 and no cap --
  which undid 52% to 75% of three known warps where the paper's settings
  undid 93% to 97%. The public code's settings are the `PUBLIC_*` constants
  of `sbci.conseal`, and any of them can be passed. The update is still the
  public code's, a stationary velocity field with the analytic derivative,
  which refuses a step that would fold a triangle. The paper's fork composes
  each step directly onto the last and differentiates by central
  differences: its warp of two real subjects folded 111 triangles, so it is
  not followed; its edge on small warps came from where its descent stopped
  and how narrow its kernel is, both of which the defaults now take.
  PORTING.md item 7 explains the lineage.
- **Ten errors in the reference's registration are corrected.** Its gradient
  adds a term in the wrong tangent frame and differentiates a differently
  normalized kernel; a refused warp step still enters its velocity field; a
  rising cost is accepted as convergence; its cotangent Laplacian weights each
  edge with an adjacent angle instead of the opposite one; the square root's
  chain rule divides by a floor where the density was clamped to zero; the
  tangent basis it shares with ENCORE carries a wrong m = 0 term in its
  Legendre derivative recurrence,
  which leaves the basis fields right but their divergences up to twice too
  large (PORTING.md item 4); and its Karcher median collapses onto the
  subject it starts from whenever that subject's square-root density rounds
  to a squared norm below 1, which float32 endpoint weights make routine
  (PORTING.md item 9). The port also smooths the velocity field with the
  connection Laplacian, carrying each neighbour's vector to the vertex by
  parallel transport, where the reference smooths the two frame components
  as scalars, which distorts the field near the coordinate poles; and it holds
  the rotation of the rigid initialization exactly, outside the velocity
  field, where the reference holds it as the field itself: realized 1.6
  degrees off at 150 degrees and eroded by every later smoothing. None of it
  can be switched back: `strict_upstream=True` reproduced all of it but the
  recurrence, to the digits of the MATLAB reference run, until the defaults
  were shown to undo known warps better (PORTING.md items 7 and 22).
- **Rigid initialization is off by default**, as in the reference's own
  example; `init_rotation=True` runs a rotation search first, over every
  rotation: the 60 icosahedral rotations each composed with turns out to 44
  degrees, so that no rotation is more than 12.5 degrees from one scored, the
  best then polished to 1/64 degree. The two hemispheres' turns are chosen
  together, the streamlines between them included, so a hemisphere that looks
  alike after a half-turn takes the turn they agree with, and a turn is kept
  only when it lowers the cost. The rotation found is held exactly while the
  registration deforms after it. The reference's search reached 20 degrees
  from the icosahedral rotations and kept what it found, so a hemisphere
  turned 40 degrees came back 142 degrees off (PORTING.md items 18 and 42).
  The exported warp keeps it as
  `lh_rigid` and `rh_rigid`; its
  vertices are the whole map.
- **The stopping threshold is absolute, with a cap.** The public code's
  1e-4 is a quarter of the whole cost when two subjects are alike, and
  stopped the registration after a few iterations; the default 1e-6 lets it
  run on. A small warp's whole cost is small, so 1e-6 still stopped one early,
  0.06 to 0.09 degrees from the truth on warps under two degrees where the
  descent, run on, reaches 0.005 to 0.012. Since 11 October 2026 the
  threshold is capped at `relative_threshold=1e-5` of the starting cost: the
  descent stops only when a step's fall is below both, which leaves two
  different subjects stopping where 1e-6 stopped them and lets a small warp
  run on (`relative_threshold=0` turns it off). On item 7's synthetic subject the public code's
  settings undid a third of a known deformation and the paper's, at
  `threshold=1e-7`, four fifths (PORTING.md item 7, measured before item 8
  corrected the divergence); on three known warps of sub-100307, 52% to 75%
  against 93% to 97% (item 19).
- **The Karcher median used to stop on one subject, through rounding.** With
  `template=None` the median starts at the subject nearest the mean and takes
  Weiszfeld steps until the mean direction to the subjects is shorter than
  0.005, as `get_template` does.
  The reference never renormalizes the square-root densities, and float32
  endpoint weights leave each one's squared norm about 1e-10 off 1. When the
  starting subject's falls below 1, the reference's coincidence test misses
  it, the subject gets a Weiszfeld weight of about 7e4, and the first mean
  direction is already shorter than 0.005: the template *is* that subject, its cost 0, and
  everyone else is registered onto its bundles. That is what happened on the
  eleven released young adults, whose median landed 0.001 degrees from
  sub-212116 (squared norm 1.7e-10 below 1) and 24 to 27 from the others --
  an effect these notes had put down to the subjects sitting evenly around the
  mean -- and in the synthetic checks of PORTING.md item 7, at three degrees
  of anatomical spread and not at two, because the starting subject's norm
  rounded below 1 in one cohort and above it in the other. The port
  normalizes the densities and treats a subject within 1e-6 radians of the
  estimate as coincident: the median of the eleven now sits 0.4 degrees from
  their mean and 17 to 20 degrees from every subject at the public code's
  bandwidth (PORTING.md item 9), 21 to 25 at the default's (the cohort
  figure's run, item 21). With two subjects the
  median is any point between them, and the template is the one halfway, their
  normalized sum, in either order; until October 2026 it started from whichever
  subject rounding put nearer their mean and ended a fifth of the way to the
  other, so two machines could differ. Pass `template=` the subject to hold
  fixed, or a square-root density computed beforehand -- the normalized mean
  built above, for one -- to choose another.
- **The default settings onto one subject can align away a real
  difference.** With the paper's settings and the template collapsed onto a
  subject, the planted bundle of the synthetic cohort in PORTING.md item 7
  (`anatomy=0.05`) is gone from a rank-4 FPCA that finds it unaligned, after
  ENCORE, after the same settings onto the mean template, and after the public
  code's (clamp 0.2, smoothing 5%) onto that same subject: an unclamped,
  unsmoothed warp can match one subject's bundles exactly. A cohort template
  keeps the difference, and so do the public code's settings: when
  registering a cohort onto one subject and a difference between subjects must
  survive, pass them as they were measured, `delta=0.05, max_iterations=100,
  threshold=1e-4, step_clamp=0.2, viscosity=0.05, sigma=0.005,
  relative_threshold=0, halvings=0` (PORTING.md item 7), not the clamp and
  smoothing alone, which with the paper's step, threshold and iteration cap
  were never measured on it. This was measured before the kernel was narrowed
  and the cap added.
- **A step that raises the cost, or would fold a triangle, is halved and
  tried again.** A hemisphere whose step would fold is halved on its own; a
  step that raises the cost is halved on both hemispheres; up to
  `halvings=5` times (`sbci.conseal.STEP_HALVINGS`), after which the
  endpoints go back to the last state kept and the descent stops.
  `halvings=0` stops at the first such step, as every run before PORTING.md
  item 42 did, bit for bit; `scripts/hcp_figures.py` passes it, so the
  figure below and those in docs/RESULTS.md come back as they were
  published. Default runs change wherever a step would rise or fold: of 20
  synthetic registrations at the default settings, none met a rise; the 12
  of known warps came out the same, bit for bit, and 7 of the 8 between two
  subjects met steps that would fold and ended 0.002% to 0.1% lower in cost
  (PORTING.md item 42).

![Alignment with a known answer](docs/figures/alignment_recovery.png)

*The endpoints of sub-100307's 803,741 streamlines moved by a known smooth
warp (degree 4, 1.6 degrees on average, 4 at most) and registered back onto
the undeformed subject, both through the package's smoother. Top: how far the
endpoints still are from where they started, vertex by vertex. Bottom: the
same as a histogram, and the cost per iteration. ENCORE, with its default
degree-6 basis, brings the endpoints back from 1.63 to 0.20 degrees in
ten steps; ConSEAL at its default settings, with `halvings=0` as the descent
ran before PORTING.md item 42, to 0.02 degrees in eighty. The
reference has to go through the same smoother as the deformed copy, and the
warp has to be one a smoothed density can see; PORTING.md item 7 shows what
happens otherwise.*

## Running the alignments on a GPU

Both alignments run on a CUDA GPU when asked. Everything else in the package
runs on the CPU, and so do they by default.

```bash
pip install "sbci[gpu] @ git+https://github.com/sbci-brain/SBCI_Toolbox_Python.git"   # + CuPy for CUDA 12
```

Another version of CUDA takes its own CuPy package (CuPy's installation guide
lists them). Then:

```python
alignment = sbci.align(subjects, device="gpu")                 # ENCORE
registration = sbci.endpoints_align(subjects, device="gpu")    # ConSEAL
```

`Encore` and `ConSEAL` take the same argument, and `scripts/hcp_figures.py`
takes `--device gpu`. What comes back is what the CPU gives back: NumPy
arrays, floats, and connectomes on the CPU. Without CuPy, or with no GPU in
sight, `device="gpu"` is refused before any work, saying which is missing.

**What runs on the GPU.** The densities over pairs of vertices -- 5,124 x
5,124, 210 MB each on ico4 -- and their transport through a warp; the costs
and the templates; and ConSEAL's streamline endpoints, their density and
their relocation on the grid, and ConSEAL's rotation search (`init_rotation`).
The warps and their gradients against the velocity basis stay on the CPU,
where they are small.

**How close it comes.** Every step agrees with the CPU to rounding, and the
endpoints are relocated bit for bit. A whole registration cannot be held to
that: its warps locate points on the mesh, and where a point lies on an edge
rounding decides which face carries it, after which the descent goes its own
way. The CPU does the same with itself, so the measure is the CPU's own
spread: its result when one input moves by one unit in the last place, which
`tests/test_gpu.py` allows the GPU twenty times over, or ten times the farthest
of ten such twins of each quantity (`tests/reference/gpu_probe.py spread`). On
two of the released subjects (PORTING.md items 26 and 27), one ENCORE
registration on a V100 ends 2.7e-8 of its cost trace and 2.2e-7 of its aligned
density from the CPU's, where the CPU's twin ends 3.7e-8 and 1.8e-7 from it;
ten iterations of ConSEAL end 2.0e-9 of their costs from the CPU's (the twin
4.0e-9), with the endpoints at most 3.9e-5 radians from where the CPU puts
them (the twin 3.5e-5) and 99.99% of them in the same face. Run twice, the GPU
gives the same bits.

**How fast.** On two of the released subjects, against eight cores of the
same node, an Intel Xeon Gold 6148 (`tests/reference/gpu_probe.py`; the last
row, PORTING.md item 28; ConSEAL's rows timed again once its search of the
grid ran in threads on the CPU, item 36):

| | 8 CPU cores | a V100 |
| --- | --- | --- |
| ENCORE: the template of three subjects | 72.5 s | 1.1 s |
| ENCORE: one registration, 19 steps | 84.9 s | 7.0 s |
| ConSEAL: a subject's density and its derivatives | 1.7 s | 0.05 s |
| ConSEAL: relocating 1.6 million endpoints | 3.4 s | 0.72 s |
| ConSEAL: ten iterations of a registration | 65.9 s | 13.5 s |
| ConSEAL: three iterations after the rotation search before item 42 (`init_rotation`) | 214.4 s | 21.2 s |

Before item 36 the CPU took 17.2 s to relocate the endpoints and 242.5 s for
the ten iterations, so the V100's lead there fell from seventeen times to five.

The GPU's first call takes a second or two more, compiling CuPy's kernels,
which are kept on disk for the next. The eleven aligned as the cohort figure
aligns them took 48 s for ENCORE and 6.6 minutes for ConSEAL on a V100, where
eight cores of Longleaf's AMD EPYC nodes took six to 21 minutes and 1.2 to 2.2
hours, by the node, before item 36 about halved ConSEAL's time on the CPU. Over the eleven the GPU's results lay about as far from
the CPU's, at most, as the CPU's own twins -- an aligned density 5.6e-6 from
the CPU's, the twins 7.1e-6 -- though one subject's lay seven times as far as
that subject's twins (5.6e-6 against 8.2e-7); the mean pairwise correlations
are the CPU's to six decimals (PORTING.md items 26 and 28).

**A registration, subject by subject.** Aligned as the cohort figure aligns
them -- ENCORE ten steps with four backtracks, ConSEAL thirty iterations -- one
registration of a released subject took, on average
(`tests/reference/registration_timing_probe.py`, PORTING.md item 28):

| | 8 CPU cores | a V100 | a GTX 1080 |
| --- | --- | --- | --- |
| ENCORE: each of the eleven onto their template | 24.6 s | 2.9 s | 4.2 s |
| ENCORE: each of the other ten onto the first subject | 23.1 s | 2.5 s | 3.7 s |
| ENCORE: the template itself | 54 s | 2.3 s | 5.4 s |
| ConSEAL: each of the eleven onto their template | 2.4 min | 35.5 s | 1.8 min |
| ConSEAL: each of the other ten onto the first subject | 2.6 min | 35.5 s | 1.8 min |
| ConSEAL: the template itself | 57 s | 2.5 s | 5.6 s |

All but one registration ran its full count of steps (one of ENCORE's took
seven), so onto the template or onto a subject costs the same; the template
adds its own estimate. The CPU's were
eight cores of an AMD EPYC 75F3 for ENCORE and of an EPYC 9654 for ConSEAL,
among Longleaf's faster nodes: on others the eleven took up to 3.7 times as
long with ENCORE and twice as long with ConSEAL. ConSEAL's CPU rows were timed
again on one EPYC 9654 node once its search of the grid ran in threads
(PORTING.md item 36): a registration took 5.4 minutes before and 2.4 after,
and the eleven onto their template 61 minutes and 28. A ConSEAL iteration
costs two to eight and a half times an ENCORE step: ENCORE carries a density
through the warp by interpolation, three weights a row, where ConSEAL carries
a subject's 1.6 million endpoints, finds each one's triangle on the grid again
-- in threads on the CPU since item 36 -- and rebuilds the density through a
kernel of 32 entries a row, with its derivatives.

**Memory.** One registration holds 2.5 GB on the GPU with ENCORE and 3.9 GB
with ConSEAL, so a 16 GB card is plenty. A template keeps as many of the
subjects' square-root densities on the GPU as fill less than half its free
memory and sends the rest across at each step, so a cohort is not limited by
the card.

On Longleaf the GPUs are in the `volta-gpu`, `a100-gpu` and `gpu` (GTX 1080)
partitions, which take `--qos=gpu_access`. Load CUDA beside Python -- without
it CuPy sees the GPU but cannot compile its kernels, and `device="gpu"` is
refused saying so -- and add CuPy to the environment once:

```bash
module load python/3.12.4 cuda/12.6
source /work/users/x/y/xya/sbci-venv/bin/activate
pip install -e "$HOME/sbci[gpu]"
sbatch -p volta-gpu --qos=gpu_access --gres=gpu:1 job.sh
```

## The cohort, end to end

The example subjects show the alignments. The question of an association
goes to all 946 HCP Young Adult subjects with complete pipeline output, which
`sbci download hcp-ya --all --sc-only --out hcp-ya-full` fetches (47 GB; without
`--sc-only`, the FC as well, 85 GB); `tools/build_hcp_cohort.py`
builds them from the pipeline's output for anyone with HCP access. Sex, the age band
and fluid intelligence come from the HCP's open-access table, and the age
band enters as its midpoint; head size, which differs between the sexes, is
FreeSurfer's estimated intracranial volume from each subject's `aseg.stats`.
The 946 are not independent: they include twins and siblings, and family
membership comes from the HCP's restricted table, which has its own data use
agreement. docs/RESULTS.md reports what the analysis finds; these pages, which
name the released subjects, quote none of what a family table went into.

```python
import csv
from pathlib import Path
import numpy as np
import sbci
from sbci.download import fetch_cohort

paths = fetch_cohort(out="hcp-ya", modalities=["sc"])      # the eleven's SC, 560 MB
subjects = [sbci.load(p) for p in paths]

# ENCORE on the densities: six to 21 minutes on eight AMD EPYC cores for the eleven, by the node
alignment = sbci.align(subjects, max_iterations=10)
alignment.aligned[0]                                       # subject 1's warped density, dense
# ConSEAL on the endpoints, as docs/RESULTS.md ran it (two hours before PORTING.md item 36,
# about half that since; see the ConSEAL notes)
registration = sbci.endpoints_align(subjects, max_iterations=30)
for i, cc in enumerate(subjects):
    cc.endpoints = registration.aligned_endpoints(i)
aligned = [cc.smooth(kernel="shk", mask_medial_wall=True) for cc in subjects]

# the association, on the 946: a batch job with 230 GB of memory
table = {f"sub-{r['Subject']}": r for r in csv.DictReader(open("unrestricted.csv"))}  # the HCP's open-access table
family = {f"sub-{r['Subject']}": r["Family_ID"] for r in csv.DictReader(open("RESTRICTED.csv"))}  # restricted
cohort = [p.name.split("_")[0] for p in sorted(Path("hcp-ya-full").glob("sub-*_sc.h5"))]
cohort = [s for s in cohort if table[s]["PMAT24_A_CR"]]    # those with a score
files = [f"hcp-ya-full/{s}_sc.h5" for s in cohort]
reduction = sbci.reduce(files, rank=20)                    # FPCA, one file at a time
rows = [table[s] for s in cohort]
score = np.array([float(r["PMAT24_A_CR"]) for r in rows])  # fluid intelligence
female = np.array([r["Gender"] == "F" for r in rows], dtype=float)
band = np.array([{"22-25": 23.5, "26-30": 28, "31-35": 33, "36+": 37}[r["Age"]] for r in rows])
count = np.array([sbci.load(f).metadata["streamline_count"] for f in files]) / 1e6
volume = ...   # per subject: EstimatedTotalIntraCranialVol from T1w/<id>/stats/aseg.stats (litres)
design = np.column_stack([score, female, band, count, volume])
groups = [family[s] for s in cohort]
result = sbci.local_test(reduction.scores, design, terms=[1], groups=groups)
result.significant()                                       # components tracking the score, given the rest
sex = sbci.local_test(reduction.scores, design, terms=[2], groups=groups)
effect = sex.effect_map(reduction, alpha=0.05)             # one value per vertex, significant components only
sbci.load(files[0]).plot(effect, mesh="fsaverage", engine="pyvista")
```

`terms=[1]` tests the score column only: column 0 is the intercept the test
adds, and columns 2 to 5, sex, the age band, the streamline count and head
size, stay in the model as nuisance; `terms=[2]` tests sex the same way. The intercept is
always column 0, so a design may not carry a constant column of its own: a
design built with a column of ones, as statsmodels' `add_constant` makes it,
needs `add_intercept=False`, and a covariate that does not vary in the
subjects at hand -- sex within a single-sex subset -- has to be dropped. Both
are refused in words rather than guessed at; until October 2026 a constant
column was taken as the intercept, which renumbered the columns of a subset
whose covariate happened to be constant. A column of zeros can be neither, so
it is kept and fits as nothing: a dummy for a site or level absent from a
stratum needs no change between strata, though it cannot itself be tested. Dummy codes for every level of a
factor carry an intercept too, implicitly: with `add_intercept=False` they are
tested exactly as the same factor coded against a reference level, but need
`terms=` named, since testing every column would test the intercept with
them. `groups=` makes the
families the units of the test (*Testing scores against a covariate*, above).
docs/RESULTS.md reports what this finds on the 943 with a score, and what the
families as clusters change: counted as independent, related subjects make
every p-value too small, which is the error `groups=` is there to prevent. The rank
matters as well (PORTING.md item 5).

**Running it on Longleaf.** `reduce` holds the cohort once, as one dense
float64 array, 199 GB for 946 subjects. Given paths, or a sequence whose items
are loaded when indexed, it reads one subject at a time, so the files need not
be held as well. The fit of the 943 peaked at 196 GiB; ask for 230 GB. Ask for
the cores as one task, `--ntasks=1 --cpus-per-task=8`: with eight one-CPU
tasks the cluster sets `OMP_NUM_THREADS=1`, and the linear algebra then runs
on one core. With eight threads the rank-20 fit of the 943 took four to five
and a half hours, loading included, depending on the node.

The pipeline is checked against a planted answer on a synthetic cohort
(`sbci.example_cohort()`, one bundle scaled by a synthetic age) in PORTING.md
items 5 and 7: what more anatomical variation does, what aligning first does
to the analysis, and which solver start reaches the planted component.

## Carrying a warp to another template

ENCORE and ConSEAL estimate a warp of the sphere the grid lives on. Data
registered to another template -- HCP's fs_LR, where MSMAll-aligned surfaces
live, or fsaverage at full resolution -- sit on a different sphere, related
to the grid's by a registration. `sbci.migrate_warp` carries the warp across:
each template vertex is taken back to the grid's sphere, moved by the warp,
and taken forward again, so the deformation is the same one seen from the
other template.

**When you would want this.** ENCORE has aligned ten subjects' structural
connectomes on the grid, and the same subjects have MSMAll-registered
resting-state or myelin maps on fs_LR 32k. The warp that made subject 4's
connectivity line up with the cohort is a correspondence of connectivity, a
map of the sphere onto itself, and it can be carried to those maps too, though
they live on a different sphere; whether it aligns them better than MSMAll
does is untested. `migrate_warp`
restates the warp on fs_LR and writes it as a deformed sphere; Workbench then
resamples any 32k map through it, and the map is aligned the way
`alignment.aligned[3]` is:

```python
alignment = sbci.align(subjects)                                 # ENCORE on the grid
warp = sbci.migrate_warp(alignment.warps[3], to="fs_LR_32k")    # the warp carries its grid's rotation
warp.to_gifti("sub-004_encore")        # sub-004_encore.L.sphere.surf.gii and .R.
```

```bash
wb_command -metric-resample sub-004.L.myelin.32k_fs_LR.func.gii \
    L.sphere.32k_fs_LR.surf.gii sub-004_encore.L.sphere.surf.gii \
    BARYCENTRIC sub-004.L.myelin.aligned.func.gii
```

The example resamples a map that sits on the group fs_LR sphere. A map that a
subject's own MSMAll registration put there went through one more map, that
subject's, which the group warp cannot know. The package does not compose the
two for you: `SphereMap.from_gifti(native_sphere, msmall_sphere)` carries
points between that subject's spheres (`forward`, `inverse`), and the warp's
`apply` moves points on the group sphere, so the composition is yours to build
from those before resampling that subject's maps.

The order of the two spheres carries the direction, and the two methods
differ in it. ENCORE's warp is a pull-back: the aligned value at a vertex is
read from where the warp sends that vertex, so the standard sphere is
Workbench's current sphere and the deformed one its new sphere, as above.
ConSEAL's warp is a push-forward: an endpoint moves with the warp, so for a
ConSEAL warp the deformed sphere is the current one and the standard sphere
the new one. `warp.apply(points, "L")` gives the same correspondence for
points you handle yourself.

![Carrying a warp between templates](docs/figures/migration_power.png)

*Top: sub-100307's own sulcal depth from its FreeSurfer reconstruction, on fsaverage (163,842 vertices per hemisphere), and what changes in it when the known warp of the recovery figure moves it (r = 0.95 with the original) and when ENCORE's warp, carried from the grid with `migrate_warp`, puts it back (r = 0.996). Bottom: ENCORE's warp on the grid (5,124 vertices), the same warp restated on fsaverage, and the known warp on fsaverage; the carried warp is 0.32 degrees from the true one on the left hemisphere shown (0.33 over both), which moved vertices 1.58 degrees on average.*

```python
alignment = sbci.align(subjects)                              # ENCORE
moved = sbci.migrate_warp(alignment.warps[0], to="fs_LR_32k")
registration = sbci.endpoints_align(subjects)                 # ConSEAL
moved = sbci.migrate_warp(registration.warps[0], to="fs_LR_32k")

moved.lh_vertices           # (32492, 3): where each fs_LR vertex lands
moved.lh_jacobian           # area ratio at each vertex
moved.apply(points, "L")    # any fs_LR-sphere points, moved
moved.to_gifti("sub-001")   # sub-001.L.sphere.surf.gii and R: deformed spheres
                            # that Connectome Workbench takes as a registration
moved.save("sub-001_fslr_warp.npz")
```

Three things to know:

- **Two frames, and they differ.** The bundled `sphere` is the pipeline's own
  parameterization, not FreeSurfer's standard sphere: the grid's vertices are
  fsaverage vertices, but their sphere coordinates sit 119 degrees from the
  standard sphere's on median. The package carries the standard-sphere
  coordinates of every grid vertex and maps between the two first.
- **fs_LR is reached through HCP's deformed sphere.** `fs_LR-deformed_to-fsaverage`
  places every fs_LR-32k vertex on the standard sphere; with the fs_LR sphere
  itself that is the registration (`tools/build_template_spheres.py`). MSMSulc
  and MSMAll differ per subject, not in the group sphere, so a group warp lands
  on fs_LR either way; a subject's own sphere pair adds one more step, which
  is left to you (`sbci.SphereMap.from_gifti(native_sphere, msmall_sphere)`,
  above).
- **The maps are piecewise linear.** Each step is a barycentric lookup with
  the weights of the ray through the point, which carry the identity and a
  rotation exactly: the identity warp migrates to the identity, and a rotation
  to its conjugate, within a few billionths of a degree, and the identity's
  Jacobian is 1 to about a part in a billion. A point carried to fs_LR and back
  returns to rounding, but for fewer than one in 10,000, close enough to an
  edge to be found in the neighbouring triangle on the way back, which return
  within 2e-6 degrees. ENCORE works on a copy of
  the grid rotated clear of the poles, and each warp carries that rotation
  (`warp.lh_rotation`, `warp.rh_rotation`, saved with it), so a reloaded warp
  migrates the same way as a fresh one; `grid_rotations=` overrides it. A
  warp without `grid_digest`, built by hand or read from an older file,
  migrates with a warning, since nothing then says which grid or frame it is in.
  Until October 2026 the rotation lived only in `Alignment.grid_rotations`,
  and a warp reloaded from disk was migrated as if unrotated, 14 degrees off.

## Writing the exchange file

```python
from sbci import ContinuousConnectome

sc = ContinuousConnectome.load("hcp-ya/sub-100307_sc.h5")
sc.to_cifti("sub-100307_space-fsLR_den-32k_desc-concon_sc.dconn.nii")
```

Three files are written: the dense connectome, a `.json` sidecar with the
metadata table, and a `_vertexarea.dscalar.nii` of fsLR vertex areas. The
connectome holds a density, so anything that integrates it -- parcellation,
totals, region means -- needs those areas; they are not recoverable from the
`.dconn` alone. An FC file holds correlations instead, each fsLR vertex
averaging the cortical ico4 vertices it overlaps: the medial wall has no FC,
and averaging its empty rows in shrank the 407 fsLR vertices beside it (until
October 2026). A vertex at most half over cortex counts with the wall and
reads 0, as `save_map` leaves it missing, so the two exports agree on which
vertices carry a value: of the 407 beside the wall, the 226 at or below one
half read 0. The three files are written under
temporary names and moved into place once all are complete.

**This does not belong on a login node.** The output is 64,984 x 64,984 in
float32, **16.9 GB on disk**, and the writer needs about 25 GB of memory and
four or five minutes. Use a batch job:

```bash
sbatch --mem=60G --time=01:00:00 --wrap="module load python/3.12.4; source /work/users/x/y/xya/sbci-venv/bin/activate; python scripts/write_exchange_file.py"
```

To read it back, use plain `nibabel` -- the package deliberately does not
provide the inverse, because 5,124 values cannot be recovered from 64,984 and
a silent round trip would degrade the data:

```python
import nibabel as nib, numpy as np

img = nib.load("sub-100307_space-fsLR_den-32k_desc-concon_sc.dconn.nii")
axis = img.header.get_axis(0)          # BrainModelAxis, 64,984 elements
row = np.asarray(img.dataobj[1234])    # one vertex's profile, memory-mapped
```

Slice `img.dataobj` rather than calling `get_fdata()`, which would pull all
16.9 GB into memory at once.

### Checking it with Connectome Workbench

Workbench is the reference reader for this format, and it is already on
Longleaf. Use **1.5.0** -- the 2.0.1 build on this cluster is missing
`libglapi.so.0` and will not start.

```bash
module load connectome/1.5.0
wb_command -file-information sub-100307_space-fsLR_den-32k_desc-concon_sc.dconn.nii
```

On sub-100307 this reports `Type: CIFTI - Dense`, `Structure:
CortexLeft CortexRight`, 64984 x 64984, and `32492 out of 32492 vertices` for
each hemisphere -- so Workbench's own reader agrees with the header the writer
produced. The phrase "out of" is worth noting: it is Workbench saying the file
covers every vertex of the mesh including the medial wall, rather than the
59,412 cortical grayordinates HCP files usually carry. That is the convention
still open for ratification in SPEC_QUESTIONS.md item 4.

`wb_view` is the graphical browser, but it needs a display; from Longleaf that
means an OnDemand desktop session rather than a plain `ssh`.

## Functional connectivity from the HCP's resting state

`tools/build_hcp_fc.py` builds each FC file from the HCP's own processing: the
four ICA-FIX-cleaned resting-state runs,
`rfMRI_REST{1,2}_{LR,RL}_Atlas_hp2000_clean.dtseries.nii`, each 1,200 frames
of 0.72 s on the 32k fs_LR surface.

```bash
python tools/build_hcp_fc.py --manifest manifest.csv \
    --fmri /hickory/proj/STOR/zz10c/HCP_fMRI --fmri more_runs/ \
    --spheres /overflow/zzhanglab/encore_project/encore_paper_code/prediction_subs \
    --fslr fslr/ --mapping mapping_avg_ico4.npz --out hcp-ya-fc
```

By default a subject's four runs make one FC. `--runs REST1_LR REST1_RL
--session REST1` makes one day's instead, from that day's two runs, written
`sub-<id>_ses-REST1_fc.h5`: what *How far it repeats* above reads with
`load_cohort(session="REST1")`.

**Where each vertex goes.** The SC files place streamline endpoints through
the subject's FreeSurfer registration (`?h.sphere.reg`); the HCP's time series
reach the fs_LR mesh through another one, MSMSulc. So each 32k vertex is
carried back to the subject's own surface through its MSMSulc sphere, forward
through its FreeSurfer sphere, and into the grid cell of the nearest fsaverage
vertex. SC and FC are then compared at the same place, which coupling needs.
For sub-100307 the cells are compact: in the median cell every member lies
within 2.4 degrees of its grid vertex (3.3 at the 95th percentile), against a
grid spacing of about 4, and two 32k vertices of one cell correlate in time at
a median 0.65, against 0.009 for two at random. One of the 972 subjects in the
lab's copy, sub-103010, has FreeSurfer surfaces on a different mesh from the
HCP's native one (147,746 vertices on the left against 147,449); it goes
through the two white surfaces instead (`--crossmesh`). Run on sub-100307,
where both routes apply, that one puts 91% of the 32k vertices in the same
cell as the exact route, 0.24 degrees from it at the median.

**What the FC is.** Near what the first SBCI pipeline computes, but not the
same. That pipeline, the one of Cole et al. (Human Brain Mapping 2021), is
[SBCI_Pipeline](https://github.com/sbci-brain/SBCI_Pipeline)'s
`pipeline_scripts/`: its `calculate_residual_timeseries.py` regresses out six
motion parameters, white-matter and CSF signals (five components each), the
global signal and a quadratic trend, with no temporal filtering, and its
`calculate_fc.py` correlates what is left. SBCI_Pipeline's later routes moved
the regression into FSFast, and the current pipeline,
[SBCI_Pipeline_Py3](https://github.com/sbci-brain/SBCI_Pipeline_Py3), carries
that on (its `preprocessing/preproc_step5_fmri.sh`). It regresses out the mean
white-matter and ventricular CSF signals, the global signal, motion (three
regressors from FSFast's own motion estimates, or six from the run's
`*_motion.tsv`) and a quadratic trend, with FSFast's high- and low-pass options
set at 0.009 and 0.08 Hz, and it correlates the residuals FSFast saves, which
FSFast prewhitens by default. The HCP's ICA-FIX runs have had 24
motion parameters regressed out and the components FIX classes as noise
removed, but no white-matter or CSF
signal, and these grayordinate files hold none to take it from (Smith et al.,
NeuroImage 2013); some motion and global artefact remains in them (Burgess et
al., Brain Connectivity 2016). Each run then has a constant, a linear trend and
the global signal (the mean over all grayordinates) regressed out, which takes
part of that artefact as well. A grid
vertex's series is the mean of its cell's 32k vertices; a few cortical grid
vertices at the medial wall's edge, where the HCP's mask and the grid's
differ, have none and take the nearest. Each run's series are z-scored, the
runs concatenated, and the FC is the Pearson correlation between grid
vertices, with the diagonal one and the medial wall zero. Each file records
its runs, frames and nuisance model.

At the grid's resolution these full-band data are noisy: single grid vertices
correlate weakly, and the default network stands out once they are pooled
into regions. Band-passing to 0.01 to 0.1 Hz, which the first pipeline does
not do, strengthens every measure:

| sub-100307 | full band, as released | `--bandpass 0.01 0.1` |
| --- | --- | --- |
| grid: spread of the correlations (sd) | 0.052 | 0.131 |
| grid: neighbouring vertices | 0.27 | 0.43 |
| grid: a vertex and its mirror image (homotopic) | 0.10 | 0.25 |
| Desikan regions: homotopic pairs | 0.38 | 0.54 |
| left isthmus cingulate seed: precuneus, inferior parietal, medial orbitofrontal | 0.46, 0.36, 0.31 | 0.67, 0.49, 0.49 |

The released files follow the first pipeline and are not band-passed.
`--no-gsr` keeps the global signal.

## From a pipeline run

The SBCI processing pipeline,
[SBCI_Pipeline_Py3](https://github.com/sbci-brain/SBCI_Pipeline_Py3), takes a
subject's scans to its connectomes on the grid, as `.mat` files in the run's
output folder (`OUT` in its README). The image it runs in does not include
this package, so a run normally ends at the `.mat` files, and the job's log
(`OUT/slurm-*.out`, as the pipeline's guide starts a job) says "The sbci
analysis package is not installed: no .h5 files or QC page (the .mat results
are complete)". Install the package where you work and run its two commands
by hand:

```bash
# needs: an SBCI pipeline run's output folder, OUT
sbci convert OUT/sbci_output/files/work/sub-01/dwi_pipeline/sbci_connectome \
    --subject sub-01 --out OUT/derivatives \
    --pipeline-version VERSION --container-version IMAGE@sha256:DIGEST \
    --config OUT/config/profile.conf             # writes sub-01_sc.h5 and sub-01_fc.h5
sbci qc --sc OUT/derivatives/sub-01_sc.h5 --fc OUT/derivatives/sub-01_fc.h5 \
    --run-dir OUT --out OUT/qc                   # writes qc/index.html
```

`VERSION` is the `pipeline_version` in the run's `OUT/config/versions.json`,
and `OUT/config/` holds a copy of the profile the run used, under its own name
(`profile.conf` or `profile.historical.conf` for a dataset's profile; the
`profile` in `versions.json` names it). `IMAGE@sha256:DIGEST` names the image
the run used by its digest. With the pipeline's defaults that is the image its
`workflow/image_pin.sh` pins; for release 20261123,
`sdszhauk/sbci-image:20261123@sha256:d5b6f2c64867238e0704cd408ad876460aeafe8610860391cc86c9d661feeb0a`.
A run under Docker records it, by digest, as the `container` in
`versions.json`. The `container_version` there is the release name alone,
`sbci-full:20261123`: a file given it records which release ran, not which
build, and `sbci convert` warns.

Where the input was laid out `sub-<label>/ses-<label>/`, as the pipeline's
public a-ABCD subject is, the pipeline names the work folder after the
session, so the path holds `work/ses-01/` instead of `work/sub-01/`. Give the
subject (the name of the `sub-` folder in the run's input folder) and the
session apart, `--subject sub-01 --session ses-01`, which writes
`sub-01_ses-01_sc.h5` and `sub-01_ses-01_fc.h5`. `--subject ses-01` is
refused, with exit 2. So is the pipeline's own call, where the package is
importable in its image, since it passes the session as the subject.

A run's files are not interchangeable with the released ones, even for an HCP
Young Adult subject. The release's FC comes from the HCP's ICA-FIX-cleaned
runs, full band (all four runs for 916 of the 946 subjects; *Functional
connectivity from the HCP's resting state*, above). The pipeline's HCP Young
Adult route takes one unprocessed run, REST1_LR, and cleans it in FSFast, as
that section describes.

`sbci convert` reads the folder's `smoothed_sc_avg_<bandwidth>_ico4.mat` and
`fc_avg_ico4.mat`. The lower triangle has to be empty and every value finite;
the diagonal is dropped and the medial wall zeroed, each share of the
area-weighted mass reported, and an SC with more than 1e-6 of its mass on the
diagonal is refused, since `c3_main` writes none. SC is scaled to unit mass
with the bundled vertex areas, compared with the run's `mapping_avg_ico4.npz`;
FC stays correlations. The SC file carries the streamline endpoints it was
smoothed from (`snapped_fibers.npz` on the registered spheres; without them
the unsnapped `mesh_intersections_ico4.mat`, said so in its metadata), and the
FC file its frames, runs and the profile's `FMRI_` settings. The profile is
read as text, never run: its `BANDWIDTH` and `RESOLUTION` have to agree with
the file names. Each file is checked by `sbci validate` before it takes its
name. A JSON report goes to stdout; the exit status is 0 when everything
found was written and passed, 1 for an unusable input or a failed check, 2
for a usage error.

`sbci qc` writes a page with every validator check, the checks that tie the
two files together, a few measures (the streamline count, the share of SC
mass between the hemispheres, the FC's mean and spread, the median SC-FC
coupling), figures when the plotting extra is installed, and the run's
records (`config/versions.json`, `sbci_local.json`, the manifests,
`logs/convert.json` and every non-empty `logs/*.err`). Its verdict is pass,
flag or fail; exit status 0 for pass, 1 otherwise. A measure is flagged only
against reference limits built from a whole reference population by
`tools/build_qc_reference.py` and installed with `--limits` or
`$SBCI_QC_LIMITS`; none ship yet, so the page says "no reference limits
installed" and the verdict rests on the checks.

## Using legacy pipeline output

`tools/import_legacy.py` converts existing SBCI `.mat` output into the HDF5
format, so a cohort processed with the old pipeline can be used today without
reprocessing:

```bash
python tools/import_legacy.py \
    --sc smoothed_sc_avg_0.005_ico4.mat \
    --fc fc_avg_ico4.mat \
    --mapping mapping_avg_ico4.npz \
    --subject 100307 --out derivatives/
sbci validate derivatives/sub-100307_sc.h5
```

The bandwidth is read from the SC file's name,
`smoothed_sc_avg_<bandwidth>_<grid>.mat`; `--bandwidth` is needed only for a
file named otherwise, and is refused when it disagrees with the name. The
conversion is `sbci convert`'s: the diagonal and the medial wall are dropped
and their shares of the area-weighted mass printed, an SC with mass on its
diagonal refused, and each file checked by `sbci validate` before it takes
its name. `--subject` takes `100307` or `sub-100307`, and
`--pipeline-version` and `--container-version` record where the output came
from. The SC it writes records its streamline weighting as `"unrecorded"`, so
re-smoothing it asks you to say first that its streamlines count one each, as
the legacy pipeline's `c3_main` counted them:
`sc.metadata.fields["streamline_weighting"] = "none"`.

Verified end to end on the SBCI_Toolkit example subject, in a run that
predates the validator's stricter checks of PORTING.md item 42: both files
passed every validator check, `to_atlas(Schaefer200)` returns a 200x200 matrix
retaining 99.98% of the connectome mass, and SC and FC correlate at r = 0.26
across the 19,900 region pairs.

## What raises, and what it tells you

What most code needs is reachable straight off `sbci`, and so is every
submodule, so `import sbci` is all the import line anyone needs; the rest is
named by its module, such as `sbci.atlas.UnknownAtlasError`,
`sbci.download.TermsNotAccepted` and `sbci.conseal.ConSEAL`:

```python
import sbci

sbci.load, sbci.smooth, sbci.align, sbci.reduce, sbci.local_test
sbci.stats.local_test          # submodules resolve too
```

The heavier submodules load on first use, so `import sbci` costs about 300 ms
and pulls in neither matplotlib nor scipy unless you touch something that
needs them. `tests/test_api_surface.py` pins the import set.

Anything wrong with a connectome file or its contents, or with an atlas or a
region name, raises a subclass of `sbci.SbciError`. Not every input problem
does: a missing file raises `FileNotFoundError`, a malformed subject table or
eigenpair file a plain `ValueError`, and a mistake in a call's own arguments a
`ValueError`, `TypeError` or `IndexError`. So a pipeline that reads many files
catches `OSError` beside `SbciError`, as the command line does:

```python
try:
    cc = sbci.load(path)
except (sbci.SbciError, OSError) as exc:          # OSError: a missing or unreadable path
    print(f"{path} is unusable: {exc}")
```

`SbciError` subclasses also derive from the built-in exception you would reach
for first -- `FormatError` is a `KeyError`, `MetadataError` is a `ValueError`
-- so existing code keeps working.

Names that do not exist suggest ones that do, rather than printing the whole
catalogue:

```python
>>> sbci.load_atlas("Shaefer200")
UnknownAtlasError: unknown atlas 'Shaefer200'. Did you mean 'Schaefer200' or 'Schaefer900' or 'Schaefer800'?
>>> sbci.load_atlas("Desikan").region_mask("LH_banksts")
UnknownRegionError: aparc has no region named 'LH_banksts'. Did you mean 'LH_bankssts' or 'RH_bankssts' or 'LH_parsorbitalis'?
```

The common cases:


| Call | Raises | Because |
| --- | --- | --- |
| `sc.smooth()` on a file with no `/endpoints` | `MissingDataError` | nothing to re-smooth from; the group is optional |
| `sc.smooth()` on endpoints stored as vertices only | `MissingDataError` | `shk` needs where each streamline crossed, not the nearest vertex |
| `sc.smooth()` on a file whose `streamline_weighting` is not `"none"`: one labelled SIFT2, or one `tools/import_legacy.py` wrote, `"unrecorded"` | `MissingDataError` naming the label, and how to smooth unweighted on purpose | the format stores no weights, so the result would be an unweighted density under that label |
| `fc.smooth()` | `ValueError`: only a structural connectome can be re-smoothed | a functional connectome has no streamlines |
| `sbci.load(path)` with metadata outside the format's values | `MetadataError` naming the key | an unknown kernel, a bandwidth that is not positive, a key of the other modality, a version that is not MAJOR.MINOR.PATCH |
| `find_basis()` finding damaged toolkit files | `MissingDataError` naming them and `sbci basis --force` | their SHA-256 is not the pinned one |
| `sbci download nonesuch` | exit status 1: `error: cohort must be one of ('hcp-ya',), got 'nonesuch'` | only the young adult cohort is released |
| `sbci download hcp-ya` in a script, the terms not yet accepted on the machine | exit status 1: `error: the hcp-ya files come under the WU-Minn HCP Consortium Open Access Data Use Terms (<URL>). A person must accept them once on this machine: ...; the acceptance is then recorded in <path>. ...` | a person runs `sbci download hcp-ya` in a terminal and types I agree; a script that person has authorized may pass `--accept-terms`; an automated assistant stops and asks |
| `fetch_cohort(...)`, the terms not yet accepted | `sbci.download.TermsNotAccepted`, a `RuntimeError`, with the same words, naming `accept_terms=True` for a script the person has authorized | as above |
| `sbci.load("x.dconn.nii")` | `InvalidFileError`: an exchange file, which the package writes but does not read | the resampling to fsLR-32k is many-to-one; load the `.h5` |
| `sbci.load_atlas("Shaefer200")` | `sbci.atlas.UnknownAtlasError`, naming the three closest atlas names | atlas names are looked up, and a typo should not read as "no such atlas" |
| `sc.coupling(fc, labels=...)` without `scope="region"` | `ValueError`: labels= goes with scope='region' | the other scopes have no regions |
| `sc.coupling(fc, atlas=...)` without `scope="discrete"` | `ValueError`: atlas= goes with scope='discrete' | a region's own pattern takes `labels=` instead |

Every message in the table says what has to happen.
