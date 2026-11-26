# SBCI Toolbox — implementation blueprint

**Work package 2 of the Usability Implementation Brief.** A plan for the `sbci`
Python package: what it is, what "finished" means, what exists today, what
order the rest should be built in, and which decisions are holding it up.

## What this document asks of you

Most of the remaining work needs no input. **Seven decisions do** (two of them
answered since: Q6, and Q13, still to be written into the spec), and they are
listed in section 9 with an owner and an
estimated lead time against each.
Annex A gives each one in full, with the evidence and a recommendation.

One of the seven had to come from outside this work, and the project's
acceptance criterion waited on it:

- **Q6 — may we redistribute derived dense connectomes openly?** Answered
  (SPEC_QUESTIONS.md item 6): the HCP Young Adult open-access terms allow
  derived data to be redistributed under the same terms, so the 946 young
  adults are public on UNC Dataverse and `sbci download hcp-ya` fetches them.

The other six are ratifications rather than investigations: minutes of
discussion each, but everything written to disk depends on them.

**Q10, which smoother the project standardizes on, has been decided:** both
kernels ship, the choice is recorded in each file's metadata, and the spherical
kernel is the default. Released cohorts therefore stay canonical and
nothing is reprocessed. Annex A records the reasoning; section 7 records the
work it creates.

## Contents

1. What this package is
2. Definition of done
3. Architecture
4. Where things stand
5. The verification standard
6. What blocks what
7. Plan
8. Risk register
9. Decisions needed, with owners
10. Annex A — the open questions in full

[[pagebreak]]

## 1. What this package is

One installable library, `sbci`, that replaces five MATLAB-era repositories and
lets a neuroimaging lab with no contact with this group analyse a continuous
connectome without MATLAB, without the pipeline, and without asking anyone.

**In scope (WP2):** the file format reader and writer, the small public API,
the atlases, the surface geometry, the validator, the command line, and the
ported numerical methods.

**Out of scope, and deliberately so:** the processing pipeline and fast path
(WP3), the container and documentation site (WP4), the notebooks and benchmark
(WP5), and the Wanda skills (WP6). WP2 is on the critical path for all four,
which is the main reason its interfaces must be frozen early and its numbers
must be right. The handoff from processing into the package is
`sbci.load_cohort` (USAGE.md, *Checking a cohort before an analysis*): a
folder of `sub-<id>[_<key>-<value>...]_<sc|fc>.h5` files and a table of
subjects, checked file by file and against each other.

## 2. Definition of done

The brief gives one acceptance criterion. Everything below serves it.

```python
pip install sbci
sbci download hcp-ya --subject 100307

from sbci import ContinuousConnectome, load_atlas
cc = ContinuousConnectome.load("sub-100307_sc.h5")
M  = cc.to_atlas(load_atlas("Schaefer200"))
p  = cc.seed(vertex=1234)
cc.plot(p)
cc.to_cifti("sub-100307_sc.dconn.nii")
```

On a machine nobody here configured, from a blank environment, in under five
minutes. The criterion runs as written: sub-100307 is one of the released
subjects, and the download line leaves `sub-100307_sc.h5` in the current
directory for the next to load. Encoded in `tests/test_five_minute_start.py`, which runs when `SBCI_DOWNLOAD=1` or
`SBCI_HCP_DIR` is set, and run by CI's `five-minute-start` job from a blank
environment on every push: the wheel installs, the subject downloads, and the
lines run, in 74 seconds on a laptop. The export line is left
out of the test, since it writes 16.9 GB; `scripts/write_exchange_file.py`
checks it end to end.

| Line | Status | Waiting on |
| --- | --- | --- |
| install the package | wheel builds, installs clean, imports elsewhere | publishing to PyPI; the name is free |
| download a subject | implemented: `sbci download hcp-ya` (any of 946 HCP Young Adult subjects, SC with endpoints and FC; the tutorial's eleven by default) from UNC Dataverse, doi:10.15139/S3/NDAJYX; verified by the package's index, the HCP's terms accepted once a machine and written beside the files | — (Q6 decided: the young adults, published on UNC Dataverse) |
| load a connectome | works, validated on real data | — |
| aggregate to an atlas | works, exactly 200×200 on real data | — |
| take a seed profile | works | — |
| plot a surface map | works on inflated, white, pial and spherical surfaces | — |
| export to CIFTI | works; writes a 16.9 GB fsLR-32k dense connectome | — |

**Every line works on the released subject but the first.** `pip install
sbci` waits on publishing to PyPI; until then `pip install
git+https://github.com/sbci-brain/SBCI_Toolbox_Python.git` stands in for it.

## 3. Architecture

A user holds exactly one object. Everything else is a function on it.

```
ContinuousConnectome          the only object a user constructs
├── load / save               HDF5 computational file
├── to_cifti                  fsLR-32k exchange file
├── to_atlas                  region matrix, area-weighted
├── seed                      one vertex's or region's profile
├── coupling                  structure–function coupling
├── smooth                    re-smooth from endpoints
├── reduce                    reduced-rank scores
└── plot                      surface figure
```

```
src/sbci/
  spec.py          every on-disk convention, in one place
  metadata.py      the key contract; a file missing keys does not load
  grid.py          condensed ↔ dense on the 5124-vertex ico4 grid
  io/              hdf5.py, cifti.py
  connectome.py    the object above
  parcellation.py  vertex → region aggregation            [ported]
  smoothing.py     the kernels                            [see section 7]
  coupling.py      the three SFC forms                    [ported, verified]
  reduction.py     FPCA scores                            [ported, verified]
  alignment.py     ENCORE                                 [ported, verified]
  conseal.py       ConSEAL, endpoint alignment            [ported, verified]
  stats.py         local inference                        [no reference]
  cohort.py        files matched to a subject table, SC paired with FC, a report
  templates.py     a warp carried to fs_LR or fsaverage
  export.py        maps and region tables for other software
  download.py      the release on UNC Dataverse, any subject by its own bytes
  atlas.py         44 bundled parcellations
  surface.py       bundled meshes
  plotting.py      surface figures
  render.py        lit surface rendering through PyVista   [the render extra]
  _device.py       the alignments on the CPU or a CUDA GPU
  errors.py        the SbciError family
  examples.py      a synthetic connectome, for a start with no download
  validate.py      the checks behind `sbci validate`
  cli.py           `sbci download` / `validate` / `info` / `example` / `atlases` / `cohort` / `basis`
```

**Design rules that have earned their place.** The specification lives in one
module, so changing a convention is a one-file change. The loader refuses an
underspecified file rather than defaulting — a silently defaulted bandwidth
makes two incomparable files look comparable. Every method is a port checked
against its reference and against independent mathematical invariants, and
misuse raises an `SbciError` that names what has to happen. Heavy
dependencies are optional: a
compute node running the pipeline should not need a rendering stack.

[[pagebreak]]

## 4. Where things stand

The suite passes and lint is clean (`pytest -q` prints the current count, and
PORTING.md's latest item with a *Verified* suite line the count at its last full run).
Repository at `~/sbci` on
Longleaf; environment at `/work/users/x/y/xya/sbci-venv` (scratch, rebuilt by
`scripts/setup_longleaf.sh`); reference checkouts and MATLAB reference output
under `/work/users/x/y/xya/`.

**Working, and verified against real data**

- HDF5 read and write; both example files pass every validator check
- `to_atlas` — 200×200 for Schaefer200, retaining 99.98% of connectome mass;
  Desikan retains 100.0000%, consistent with its full cortical coverage
- 44 atlases bundled in 238 kB, region counts matching each published atlas
  (Desikan 68, Glasser 360, Gordon 333, Yeo-7 14) except where ico4 is too
  coarse (Schaefer-900, Schaefer-1000 and CoCoNest-500: 899, 999 and 499
  regions; USAGE.md, *Atlases*)
- Riemannian kernel smoothing — 4.4 s per subject, against a WP3 target of
  60 s and the current pipeline's 2–8 hours
- Structure–function coupling, all three forms
- Coupling reproduces the known biology on the eleven young adults: highest
  in the pericalcarine, cuneus and lateral occipital cortex, lowest in the
  cingulate and entorhinal cortex (PORTING.md item 2)

**Built since this section was first written:** the spherical kernel `concon` applies
(PORTING.md item 6, r = 1.000000 at full scale, but for the south pole of each
hemisphere, which the binary never writes), FPCA (item 5), ENCORE (item 4),
ConSEAL (item 7), and the subject download, `sbci download hcp-ya`, which
fetches any of the 946 HCP Young Adult subjects published on UNC Dataverse and
verifies each file.
Ahead of WP5, two notebooks run on young adults are in `notebooks/`: how far a
continuous connectome repeats, across days and across halves of its
streamlines, and prediction with every fit inside the training folds. The
paper's three worked examples followed as `01_explore`, `02_coupling` and
`03_cohort` (PORTING.md item 40).

### The exchange file, as built

`to_cifti()` writes a CIFTI-2 dense connectome on fsLR-32k: 64,984 x 64,984 in
float32, **16.9 GB**, which plain `nibabel` and Connectome Workbench open
without this package. Beside it go a JSON sidecar with the metadata table and a
`.dscalar.nii` of fsLR vertex areas, without which the values cannot be
integrated.

The resampling turns on one point. The connectome is a **density**, normalized
so that `area @ D @ area == 1`, so moving it to a finer mesh is an
area-weighted *average*, not a *distribution* of each vertex's value. The
distributing form looks right -- it preserves the plain sum of the entries --
and silently loses **99.3%** of the area-weighted mass. The package stores the
raw overlap counts and normalizes by row.

Verified end to end on sub-100307, against references the resampling code
does not share (`scripts/write_exchange_file.py`):

| Check | Reference | Result |
| --- | --- | --- |
| the overlap partitions the pipeline's own vertices | `area` vector in the subject's HDF5 file | identical, maximum difference 0 |
| regions land where the pipeline puts them | `lh/rh.fs_LR.aparc.annot` | 94.3% / 94.4% of vertices |
| unit mass survives the move | `area @ D @ area` before and after | 0.999999999985 against 0.999999999876 |
| the region matrix is unchanged | Desikan on ico4 against Desikan on fsLR | r = 0.9996, 2.7% relative Frobenius difference |
| the file is readable elsewhere | plain `nibabel`, no `sbci` code | both axes `BrainModelAxis`, 32,492 vertices per hemisphere, symmetric |

The last check is the load-bearing one: the two region matrices are computed
from different meshes with different label files and share no code, so their
agreement is evidence about the correspondence rather than about the
implementation.

## 5. The verification standard

This is the practice that has made the work trustworthy, and it is proposed as
the rule for everything that follows.

**No port is finished until it has been diffed against a reference run.**
MATLAB is available on Longleaf (versions 2018b–2026a), so "this cannot be
checked" is almost never true. Reference scripts live in `tests/reference/` and
their output feeds `tests/test_matlab_reference.py`, which skips cleanly where
that output is absent.

Achieved so far:

| Component | Agreement with MATLAB |
| --- | --- |
| Endpoint adjacency | bit-identical |
| Riemannian diffusion kernel | 2.01 float32-eps |
| Smoothed density | 5.15 float32-eps; through `smooth()`, normalized as stored, 3.14 |
| SFC global / discrete / local | 10.4 / 88.2 / 3.6 float64-eps, identical NaN patterns (discrete with the reference's own-entry point put back in the test) |
| Parcellation (`parcellate_sc.m`) | 1.9e-16 |
| ENCORE, with the reference's errors put back | 0.5 to 44 float64-eps stage by stage; the quantities behind its 1e-10 finite difference within its own instability (PORTING.md item 21) |
| FPCA (`ConConBasis.Fit`) | 1e-15 on every component at the reference's fixed point |
| ConSEAL, with the reference's errors put back | the reference's single precision: kernel 4e-8, gradient 5.7e-7 and 1.2e-6 (left, right), the template 2e-5 (PORTING.md item 22) |

Smoothing agrees only to single precision because the reference itself is
single precision: the eigenvalues are stored as `single`, and in MATLAB
`single .* double` yields `single`, so the whole kernel collapses to float32.
The port keeps float64 and is therefore more accurate than the reference, not
different from it.

**A second rule, learned the hard way.** A numerical diff is not sufficient on
its own. The surface meshes passed every test while being in the wrong vertex
order, because nothing checked that the mesh and the data agreed with each
other. Any bundled data now needs a test that ties it to the rest of the
package — for the meshes, that every atlas drawn on them is spatially
contiguous.

[[pagebreak]]

## 6. What blocks what

```
Q6  HCP redistribution ─────► subject download ──► acceptance test   (answered)
Q1, Q2, Q3/Q9 format freeze ► every file ever written
                              └─► WP3 fast path, WP5 notebooks
Q7  licence holder ─────────► first tagged release
```

**Q6 was the critical path, and it is answered.** It gated the second line of
the acceptance criterion and was the only item whose answer came from outside
the group. The HCP Young Adult open-access terms allow derived connectomes to
be redistributed under the same terms, so the 946 are public and the line
works (SPEC_QUESTIONS.md item 6).

**Q1, Q2, Q3/Q9 are ratifications, not investigations.** They need one meeting,
and everything downstream writes these files.

## 7. Plan

~~**Immediately, in parallel with everything else: ask HCP (Q6).**~~ Answered:
the 946 HCP Young Adult subjects are published on UNC Dataverse under the
HCP's open-access terms, eleven of them the tutorial's.

**Freeze the format (Q1, Q2, Q3/Q9).** One meeting, with recommendations
already drafted in Annex A. Until this lands, every file written is provisional
and the format version keeps its `-draft` suffix.

**Then, in dependency order:**

1. **The spherical kernel**, which the Q10 decision makes the default -- now
   **done**. It reproduces `c3_main` at r = 1.000000 at full scale on a
   released young adult, but for the grid's south pole, which the binary never
   writes. The residual recorded here for months as "a normalization or
   sampling convention" was neither: `concon`'s kernel is not the heat kernel,
   its weight is `(2l+1)^(3/2)/sqrt(4 pi)` and it has compact support, both
   read from its source once the binary was found to run. The naming the
   decision implied is applied: `shk` is the spherical kernel and the Matérn
   kernel is `matern`.
2. **FPCA reduction** -- now **done** and verified against a MATLAB run:
   every component to 1e-15 at the reference's fixed point, and at its
   default tolerance the first vector to 2.3e-16 and later ones within 6e-5,
   because the port scores the vector it returns (PORTING.md items 5 and 17).
   The dependencies that looked blocking were not
   needed: the spline layer is the identity on the grid.

**Publishing.** The name `sbci` is free on PyPI. Claiming it early costs
nothing and prevents an awkward rename later.

## 8. Risk register

| Risk | Consequence | Mitigation |
| --- | --- | --- |
| ~~Q6 answers "credentials required"~~ | resolved | the young adult open-access terms allow derived data to be redistributed under the same terms; all 946 subjects are public |
| ~~the spherical kernel port does not reproduce the released files~~ | resolved | r = 1.000000 and scale 1.000000 against `c3_main` run on a released young adult, at full scale, but for the south pole the binary never writes (PORTING.md item 6) |
| Q2 flips to "include the diagonal" | every released file must be rewritten | freeze before the first release, not after |
| Q3/Q9 picks the plain sum | the legacy importer normalizes wrongly | decide before importing a cohort |
| a cohort mixes the two kernels | the files are silently incomparable | metadata records which was used, and `sbci.load_cohort` refuses a cohort whose files mix kernels or bandwidths |
| ~~FPCA dependencies stay unobtainable~~ | resolved | none were needed; verified to 1e-15 at the reference's fixed point (PORTING.md item 5) |
| ico4 cannot resolve the finest atlases | Schaefer900, Schaefer1000 and CoCoNest_500 lose a parcel each outright | already measured and documented; do not advertise them |

## 9. Decisions needed, with owners

| # | Decision | Who | Lead time |
| --- | --- | --- | --- |
| ~~6~~ | ~~May derived dense connectomes be redistributed openly?~~ Answered: the young adults' open-access data, yes, under the same terms | — | — |
| 1 | HDF5 dataset names | WP1 owner | minutes |
| 2 | Diagonal in the stored triangle | WP1 owner | minutes |
| 3/9 | Which normalization | WP1 owner | minutes |
| 7 | Copyright holder for the licence | PI | minutes |
| 13 | Which face list the stored triangle indices refer to (SPEC_QUESTIONS.md item 13: answered, to be written into the spec) | WP1 owner | minutes |
| ~~14~~ | ~~Whether a re-smoothed file must carry nothing on the medial wall~~ Decided: `smooth()` zeroes it by default (SPEC_QUESTIONS.md item 14) | — | — |

Five of these are minutes of discussion; Q6 is answered and Q14 decided. PORTING.md records
three divergences from the references that want WP1's sign-off as well --
ENCORE's step tolerance `delta=1e-5` (item 4), where each FPCA component
starts (item 5) and the triangle convention of parcellation (item 3; the
diagonal was decided with the review of 5 October 2026) -- and one method
decision: whether the FPCA should minimize the area-weighted error (item 5,
*What the areas weight*). Q4 has one ratification left (Annex A); the
Laplace-Beltrami basis, once the open part of SPEC_QUESTIONS.md item 8, is
built from the bundled white surface, with nothing to fetch (PORTING.md item
42). Two decisions PORTING.md item 20 still lists are
the method's: whether ConSEAL's template, with `area_weighted=True`, should
take its Karcher median in the weighted measure too, and whether to offer an
unrestricted PCA beside the functional one (docs/review-2026-10-05.md).
PORTING.md item 2 leaves one question for the group, which inner product the
published figures used (the diagonal of the global coupling is moot on
connectome files, whose diagonal is zero), and
item 5 asks whoever specified the API to review the test `local_test`
chose. Everything else needs no decision — it is engineering work, already
scoped.

[[pagebreak]]

## 10. Annex A — the open questions in full

Grouped by who has to act. Numbers are stable references to
`SPEC_QUESTIONS.md` in the repository and do not run in order here.

### Tier 1 — needs an answer from outside this work

**Q6. May derived dense connectomes be redistributed openly?**
The package's `download` command needs a stable URL and a checksum manifest for
the tutorial subject and the HCP-YA cohort. Separately, and more importantly,
the brief's own open question: do the HCP data use terms permit redistributing
*derived* dense connectomes openly, or must every user hold HCP credentials?
*Why it matters:* this is the difference between the five-minute acceptance
test passing and not. If credentials are required, the criterion has to be
reworded rather than met. *Answered (SPEC_QUESTIONS.md item 6): for the HCP
Young Adult open-access data, derived connectomes may be redistributed under
the same terms, and all 946 are.*

### Tier 2 — ratifications for the format owner, minutes each

**Q1. HDF5 dataset names and layout.**
The brief specifies "upper-triangular float32 array, plus datasets for area
weights, mask, vertex coordinates, and a JSON metadata string" but not the
names. The package currently writes `/connectivity`, `/area`, `/mask`,
`/coordinates`, `/metadata`. *Recommendation: ratify as written.* Pure
convention, no technical content — but after the first file is released it
cannot change without a format version bump.

**Q2. Does the stored triangle include the diagonal?**
Currently excluded. *Recommendation: keep it excluded.* The evidence is
one-sided: the legacy structural file has an exactly zero diagonal, the
functional file has exactly 1.0, the toolkit's own parcellation strips the
diagonal before aggregating, and two of the three coupling functions always
strip it. No downstream consumer reads it.
*The honest cost:* excluding it discards genuine within-vertex structural
connectivity — streamlines with both endpoints on the same roughly 5 mm patch.
Those are mostly short U-fibres, so discarding is defensible, but it is a
choice with a cost rather than a free one.
*If this flips later, every released file must be rewritten*, because the
stored vector length changes.

**Q3 / Q9. Which normalization?**
Three conventions are in play: the MATLAB smoothing script normalizes so the
**plain sum** of the density is 1; the package's legacy importer normalizes so
the **area-weighted** sum is 1; the released files are neither, summing to
5.49e6.
*Recommendation: area-weighted.* The deciding argument is internal
consistency — the toolkit's own parcellation aggregates by integrating values
against vertex areas, which only makes sense if they are densities per unit
area. If that is what they are, the normalization must be area-weighted too.
The plain sum is exact only on a mesh with uniform vertex areas; ico4 areas
run from 57 to 68, so pairwise that is up to an 18% discrepancy. As it stands
the reference pipeline is internally inconsistent between its smoothing and its
parcellation.

**Q7. Who holds the copyright?**
The licence file currently says "The SBCI Toolbox developers". It needs the
institutional holder before the first tagged release.

### Tier 3 — no decision needed; engineering work, already scoped

**Q4. The ico4 to fsLR-32k resampling.** — **Done**, with one ratification
left: the exchange file's grayordinate convention and size (SPEC_QUESTIONS.md
item 4). Built, bundled and verified; see the note below.

**Q8. The format carries no endpoints.** -- **Decided and built.** Endpoints
now live in the computational file itself, as an optional `/endpoints` group,
rather than in a sibling: a connectome and the streamlines it was built from
then cannot be separated or versioned apart. On sub-100307 they add 22.2 MB
to a 28.0 MB file, and the group is optional so most users carry none.
`.smooth()` works from them for all three kernels; `shk` needs nothing else,
and the other two build the grid's Laplace-Beltrami basis from the bundled
white surface (SPEC_QUESTIONS.md item 8; PORTING.md item 42).

**Q11. No anatomical surface could be drawn.** — **Resolved.** The surfaces
are rebuilt from fsaverage directly, as the mean position over each grid
vertex's members under `mapping_avg_ico4.npz`. Inflated, white and pial are
bundled, agreement with FreeSurfer's own annotation is **99.9%**, and `plot()`
defaults to inflated.

The first attempt produced an anatomically scrambled mesh that passed every
check applied to it, and the diagnosis recorded at the time — that the
toolkit's anatomical meshes are in the wrong vertex order — was itself wrong.
Only the `_lps_` variants are out of step; `white_avg_ico4.vtk` and
`inflated_avg_ico4.vtk` score the same 0.8405 Desikan edge contiguity as the
grid and spherical meshes, and the rebuilt white surface agrees with the
toolkit's own to **0.26 mm median** once the LPS-to-RAS sign flip is applied.
SPEC_QUESTIONS.md item 11 carries the full table.

### Decided during preparation of this document

**Q10. Which smoother does the project standardize on?** **Both ship, with the
spherical kernel as the default and the choice recorded in metadata.**

These are two methods from two papers, not an inconsistency. The **spherical
kernel** (Moyer et al., *A Continuous Model of Cortical Connectivity*,
MICCAI 2016) inflates the cortex to a sphere and smooths with a truncated
spherical-harmonic kernel that is not the heat kernel, despite the name --
weight `(2l+1)^(3/2)/sqrt(4 pi)`, compact support (PORTING.md item 6); it
produced every released cohort. The
**Riemannian diffusion kernel** (Wang, Li and Zhang, *Imaging Neuroscience* 3, 2025, doi:10.1162/imag.a.912) uses
Laplace–Beltrami eigenfunctions on the cortical surface itself and argues that
the spherical projection distorts the estimate. From the same streamline
endpoints, at the reference bandwidths, they agree at only r = 0.68 over the
cortical vertex pairs (SPEC_QUESTIONS.md item 10): the difference the newer
paper is about.

That the two really are different geometries has been confirmed rather than
assumed. The shipped eigenpairs were checked against both candidate surfaces:
their spectrum implies a surface of 60,634 mm² by Weyl's law, matching the
measured white-matter mesh at 61,243 mm² to within 1% and nothing like the
spherical mesh at 125,513 mm². The lowest eigenvalue triplet, which on a sphere
would be a single repeated value, spreads by a factor of 2.2. The operator is
that of the folded cortex.

Consequences: released cohorts stay canonical and nothing is reprocessed; the
validator must refuse to mix kernels within a cohort; and the two take
different bandwidth parameters — `sigma` for the spherical kernel, `kappa` for
the Riemannian one — so `bandwidth` in the metadata is meaningful only
alongside `kernel`. The spherical kernel is ported and, unusually, checked
against the binary itself, at full scale: r = 1.000000, but for the one vertex
the binary never writes (PORTING.md item 6).

### Closed

**Q5. Bundled surface geometry.** Answered. Inflated, white and pial meshes
at ico4 resolution are built from fsaverage, and the spherical one converted
from the toolkit's export, the pipeline's own frame; all four are bundled,
368 kB in total, so plotting needs no download.
