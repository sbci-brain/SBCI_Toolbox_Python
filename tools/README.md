# tools

Builders of the data the package bundles, converters for the pipeline's files,
the builders of the HCP Young Adult connectomes, probes, and the tool that
deposits those connectomes. Users never need them. What the bundled-data
builders produce is committed under `src/sbci/data/`, so no release step
depends on MATLAB, FreeSurfer or the toolkit checkout; run one only to
regenerate its output after its source changes. The HCP builders and
`dataverse_deposit.py` work on data the repository does not hold (the lab's
pipeline output and the HCP's own files, on the cluster). PORTING.md says
which item each tool belongs to.

| Tool | Produces |
| --- | --- |
| `convert_atlases.py` | the 44 atlas label files, `src/sbci/data/atlases/*_ico4.npz`, from the toolkit's `*_avg_roi_ico4.npz` |
| `build_surfaces.py` | the inflated, white and pial meshes at ico4, `src/sbci/data/surfaces/`, from FreeSurfer's fsaverage |
| `convert_surfaces.py` | the sphere, `src/sbci/data/surfaces/sphere_ico4.npz`, from the toolkit's ico4 VTK export, and the canonical face order the stored triangle indices use, digest-checked |
| `build_template_spheres.py` | the fs_LR 32k registration spheres `migrate_warp` carries a warp to, `src/sbci/data/templates/fslr32k_spheres.npz`, and FreeSurfer's standard-sphere coordinates of the grid's vertices, `src/sbci/data/surfaces/fsaverage_sphere_ico4.npz` |
| `align_surface_faces.py` | puts the bundled surfaces' faces in the order the stored triangle indices refer to (SPEC_QUESTIONS.md item 13) |
| `build_resampling.py` | the ico4 to fsLR-32k overlap matrix behind the exchange format |
| `build_fsaverage4_order.py` | where each grid vertex sits in FreeSurfer's fsaverage4, `src/sbci/data/surfaces/fsaverage4_order_ico4.npz`, the order `save_map` writes GIFTI in: found by matching the inflated surfaces and, independently, through the grid's correspondence with fsaverage, the two agreeing at every vertex; needs FreeSurfer |
| `build_fslr_surfaces.py` | fsLR-32k anatomical surfaces from fsaverage, for viewing the exchange file |
| `import_legacy.py` | converts legacy pipeline `.mat` output (SC and FC) into the package's HDF5 files, by `sbci convert`'s conversion (`sbci.convert.clean`), each file checked by `sbci validate` before it is kept; `--endpoints` stores a `mesh_intersections_*.mat`'s endpoints with the SC, as Tier 4 of VERIFICATION.md needs |
| `build_qc_reference.py` | the reference limits `sbci qc` flags a measure against, from a folder of a whole reference population's files (`--expect` their number, refused otherwise), with their provenance; ship the result in the package's data as `qc_limits.json`, or point `$SBCI_QC_LIMITS` at it. Not yet run: it needs the released files |
| `build_hcp_cohort.py` | builds HCP Young Adult subjects in the package's format from the lab's pipeline output, validating every file: each subject's SC smoothed with the package's kernel from the pipeline's snapped streamline endpoints on its FreeSurfer-registered sphere, stored with those endpoints (the 946 released on UNC Dataverse, the tutorial's eleven among them). Takes a manifest of subject ids and reads nothing else from it; `--check` re-smooths each file's endpoints against its stored SC. The FC comes from `build_hcp_fc.py` |
| `build_hcp_fc.py` | HCP Young Adult FC on the grid from the HCP's ICA-FIX-cleaned resting-state runs (32k fs_LR): each 32k vertex is carried through the subject's MSMSulc and FreeSurfer spheres, so the FC sits where the SC's endpoints do, and the FC follows the first SBCI pipeline's definition, and its nuisance model as far as these data allow (USAGE.md, *What the FC is*); `--bandpass` and `--no-gsr` vary them, `--runs` and `--session` build one day's FC alone (`--runs REST1_LR REST1_RL --session REST1` names it `sub-<id>_ses-REST1_fc.h5`), and `--crossmesh` routes a subject whose FreeSurfer mesh is not the HCP's through the white surfaces (USAGE.md, *Functional connectivity from the HCP's resting state*) |
| `age_probe.py` | nothing to build: streams a cohort's SC files once and asks whether and where a subject measure shows, age by default or any column of an open-access table (`--table`, `--column`), at the vertex, region and global levels and in the leading directions of variation next to sex and the streamline count; `--groups` treats families as clusters, and `--measures` repeats the tests on measures an earlier `--out` saved; PORTING.md item 5 records what it found against fluid intelligence on the 946 young adults |
| `clustered_null.py` | nothing to build: simulates cohorts of families with no association and reports how often `local_test` rejects at 0.05, counting subjects as independent and with `groups=`, for 20 to 400 families; PORTING.md item 5, *Related subjects*, records the output |
| `encore_probe.py` | nothing to build: measures ENCORE's cost landscape around a known warp of a real subject (the oracle, the smoother floor, ConSEAL's answer in ENCORE's cost) and its recovery over the warp's smoothness, the basis order and the reference; PORTING.md item 7 records what it found |
| `dataverse_deposit.py` | the deposit of the 946 young adults' SC and FC in UNC Dataverse. `prepare` links the files, taking the tutorial's eleven from the copies first released on Google Drive, which must match the release's recorded checksums (a deposit holding any of them must give `--released`). It refuses an output folder that is or holds a source folder, and only ever removes its own links and archives. It checks each file with `sbci.validate` and against the metadata keys and values the build tools write, then puts the files in tar archives, as the repository advises keeping a dataset to about a hundred files: the eleven in `sc_tutorial.tar` and `fc_tutorial.tar`, the rest in archives of at most 50 subjects (`--per-archive`), the same subjects in an SC archive and the FC one of its number, each member checked as it is copied and the same files always giving the same bytes, an archive whose files did not change kept as it is. It writes the checksums (MD5, SHA-1, SHA-256, SHA-512) of the files and the archives, `ARCHIVES.tsv` (each archive's subjects), `subjects.csv` (sex and age band, their values checked) and the documents in `tools/deposit/`, keeping a document you edited; the README names the commit `prepare` ran from (`--ref` names it outside a checkout, and without either `prepare` refuses). `upload` takes only a deposit whose records are still as `prepare` wrote them and whose archives are all there, checks each file's checksum before it goes, and sends it to a draft dataset by direct upload, whole or in parts, to the addresses the server signs on its object store, then registers it with the checksum the server uses (`--through-server` sends it through the server instead). It resumes where it stopped and never adds a file twice after a failed request. The token is read from `DATAVERSE_API_TOKEN`, never from the command line, checked, sent only to the server over https and never shown; redirects are refused. `upload` and `verify` first ask the server for the dataset and stop on a DOI it does not hold, saying so, since each server has a DOI prefix of its own. `verify` checks the draft's names, sizes and checksums and reports second copies. Nothing here publishes. Once a version is published, `index` writes the package's index of it, `src/sbci/data/hcp_ya.json`, which `sbci download` reads: each file's archive, the offset of its bytes there (from the archive's own tar headers), its size and SHA-256, each subject's sex and age band and whether it is the tutorial's, each archive's file id, and the dataset's citation; it asks the repository with no token and refuses an archive the published version does not hold with the deposit's size and checksum |
| `md2pdf.py` | renders a project markdown document as a typeset PDF (needs `reportlab`, which no extra of the package installs) |

## The HCP builders' `--pipeline`, `--spheres` and `--mapping`

`build_hcp_cohort.py --pipeline` and `build_hcp_fc.py --spheres` name the same kind of
folder: one folder a subject, named by its bare HCP id. The release was built from the
lab's copy of the ENCORE project's subjects. In each `<id>/` folder:

- `lh_sphere_freesurfer_reg.vtk` and `rh_`, the subject's native sphere as FreeSurfer
  registered it (`?h.sphere.reg`), where the SC's streamline endpoints sit; both tools
  read them;
- `lh_sphere_msmsulc_reg.vtk` and `rh_`, the same native mesh as the HCP's MSMSulc
  registration placed it, the sphere the HCP resampled the subject's time series through
  to 32k fs_LR; `build_hcp_fc.py` carries each 32k vertex from it to the FreeSurfer
  sphere by its barycentric coordinates, so that FC sits where the SC's endpoints do;
- `snapped_fibers.npz`, the snapped streamlines `build_hcp_cohort.py` smooths.

The SBCI pipeline (github.com/sbci-brain/SBCI_Pipeline_Py3) writes `snapped_fibers.npz`,
and FreeSurfer's registered sphere under another name, `?h_sphere_reg.vtk`; it writes no
MSMSulc sphere. The spheres are ASCII VTK polydata. Where a subject's two spheres are not
one mesh, `build_hcp_fc.py` leaves that subject out, saying so, and ends with exit status
1, unless `--crossmesh` names a folder holding, per subject,
`<id>/<id>.?.white.native.surf.gii` (the HCP's native white surface) and `<id>/?h.white`
(FreeSurfer's), through which it goes instead.

`--mapping`, in both tools and `import_legacy.py`, is `mapping_avg_ico4.npz` from
SBCI_Toolkit's `example_data/fsaverage_label/`: for each of the grid's 5,124 vertices,
the full-resolution fsaverage vertices in its cell, the lists partitioning all 327,684 of
them. Each file's vertex areas are the lists' sizes, and `build_hcp_fc.py` puts a 32k
vertex, once on the subject's FreeSurfer sphere, in the cell of the nearest fsaverage
vertex.
