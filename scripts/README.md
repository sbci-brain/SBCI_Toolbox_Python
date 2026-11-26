# scripts

Worked programs, meant to be read top to bottom as much as run. Most were
written for the lab's Longleaf cluster and carry its paths
(`/work/users/x/y/xya/...`); change the constants at the top of each to run
them elsewhere (`r8_benchmark.py` takes `prediction_data.py`'s). `tour.py` and
`plot_examples.py` read the download from the folder `SBCI_HCP_DIR` names, and
`make_cohort_tables.py` writes into the folder its `--root` names. Run them with
the environment active (USAGE.md, *Setup on Longleaf*). Those that smooth, reduce
or align on the full grid belong in a batch job, not on a login node.

| Script | What it does |
| --- | --- |
| `setup_longleaf.sh` | creates (or recreates) the development environment on `/work` |
| `test.sbatch` | runs the test suite as a SLURM job |
| `tour.py` | a worked tour of the single-subject sections of USAGE.md, *Loading* through *The kernel maths* except *Exporting maps and tables*, on the tutorial subject, printing the output they quote; `SBCI_HCP_DIR=hcp-ya python scripts/tour.py [SUBJECT]`, the figure into the current folder |
| `plot_examples.py` | five worked surface figures of the tutorial subject (or SUBJECT, its argument) from the download folder `SBCI_HCP_DIR` names, into `sbci-figures/` in the current folder |
| `write_exchange_file.py` | writes the exchange `.dconn.nii` for the tutorial subject and verifies it end to end |
| `plot_exchange_file.py` | draws the exchange file itself, reading everything back from the `.dconn` |
| `audit_api.py` | runs every method in the README's capabilities table on the released young adults, in order, 22 checks (a batch job) |
| `check_hcp_ya.py` | downloads the tutorial's eleven young adults from UNC Dataverse as a user would, once a person has accepted the HCP's terms on the machine at the prompt of `sbci download hcp-ya` (its `--accept-terms` accepts them in the name of whoever runs it: a person who has read them, never an agent), and runs the main methods on it, from `to_atlas` to `reduce` and `local_test`, stopping at the first check that fails -- the cohort loader, the test-retest functions and the export are `audit_api.py`'s (under ten minutes on four cores; a batch job) |
| `hcp_figures.py` | draws the documentation figures from a downloaded or built cohort, and with `--full-cohort` the analysis of a whole cohort against an open-access trait, with `--groups` treating families as clusters, and with `--full-fc` that cohort's structure-function coupling, `--covariates` adding head motion and size (a batch job; docs/figures/README.md) |
| `make_figures.py` | draws synthetic counterparts of the documentation figures from `sbci.example()` and `example_cohort()` into a directory you name, refusing `docs/figures`: a smoke test of the figure code on a machine without the data, and the module `hcp_figures.py` imports its colours, rendering and data-free figures from; `--skip-cohort` leaves out the two slow stages, the ten-subject cohort and the alignment recovery; no document uses its output |
| `verify_all.sh` | runs every verification tier available in the environment and summarises (VERIFICATION.md) |
| `show_build.sh` | walks the whole build, printing what each stage produces |
| `make_cohort_tables.py` | the four tables the cohort notebooks and scripts read beside the connectomes, from the HCP's own exports, into the folder `--root` names (*The cohort's four tables*, below); counts only, never an id or a value |
| `reliability_data.py` | the structural half of `notebooks/reliability.ipynb`: splits thirty subjects' streamlines in two, re-smooths each half at three bandwidths, and aligns each subject's second half onto its first and the next subject's first half onto it (an array job, one subject a task), then fits a rank-20 basis to thirty other subjects of the sample and scores both halves of each split subject on it (a batch job); `components --own-basis` fits the basis to the thirty split subjects' whole connectomes instead, for the comparison the notebook prints beside the first; `draw` writes the sample itself, a hundred subjects drawn with a seed, the list kept under `ROOT` and never printed |
| `cohort_data.py` | the data behind `notebooks/03_cohort.ipynb`: the SC file of each of the 946 young adults read once (a batch job), recording the connectivity strength of every vertex, the Desikan-Killiany matrix of connection mass and the streamline count; its output is named by subject, so it stays with the data, and it reads no restricted table |
| `prediction_data.py` | the data behind `notebooks/prediction.ipynb`: three hundred young adults with a fluid-intelligence score, drawn family by family and dealt to five folds so that no family is split; for each fold a rank-15 reduction fitted to the other four, every subject scored on it (an array job, one fold a task); each subject's Schaefer-200 SC, with each region's mass with itself, and the same blocks summed with every vertex pair counted alike -- as the functional PCA's fit counts them -- beside each region's number of cortical vertices; every pair of subjects' connectomes multiplied entry by entry and summed (`gram`), the inner products a PCA of the connectomes themselves needs; and the head size and streamline count the baselines use. The family table is restricted HCP data, read from outside the repository, and the script prints counts only |
| `r8_benchmark.py` | the prediction benchmark with other features, through `notebooks/prediction.ipynb`'s own sample, folds and procedure: Desikan-Killiany and HCP-MMP matrices, and Desikan-Killiany counted from the streamline endpoints without smoothing (`data`, then `predict`, a batch job); the run docs/RESULTS.md and notebook 03 quote; prints counts and scores only |

## The cohort's four tables

The cohort notebooks (`03_cohort.ipynb`, `prediction.ipynb`, `reliability.ipynb`) and
the scripts that feed them read four tables beside the connectomes, in the folder they
call `ROOT`. `make_cohort_tables.py` builds them there from the HCP's own exports,
one argument a table, for the subjects with an SC file in `ROOT/full/data` (or, with
`--release`, the 946 of the package's index):

```bash
python scripts/make_cohort_tables.py --root ROOT \
    --unrestricted unrestricted_<date>.csv \
    --aseg 'HCP/{id}/T1w/{id}/stats/aseg.stats' \
    --motion 'HCP/{id}/MNINonLinear/Results/rfMRI_{run}/Movement_RelativeRMS_mean.txt' \
    --restricted RESTRICTED_<date>.csv
```

| Table | Source |
| --- | --- |
| `open_access_traits.csv` | the open-access table's `Subject`, `Gender` (as `sex`), `Age` (as `age_bin`, the HCP's band) and `PMAT24_A_CR` (as `fluid_intelligence_pmat24`, empty where missing) |
| `head_size.csv` | `EstimatedTotalIntraCranialVol` of each subject's FreeSurfer `aseg.stats`, in litres (`intracranial volume`) |
| `fc/covariates.csv` | the mean of `Movement_RelativeRMS_mean.txt` over the four resting-state runs, REST1_LR, REST1_RL, REST2_LR and REST2_RL (`head motion`); a subject missing a run has no row |
| `restricted/families.csv` | the restricted table's `Subject` and `Family_ID` (as `group`) |

`{id}` is the bare HCP id and `{run}` the run. The restricted table is under the
HCP's restricted data use terms: the script refuses to write it inside this
repository, and it prints counts, never an id or a value. The lab's own tables were
made before this script, so a run of it makes tables of the same kind, to be compared
with the counts the notebooks print (943 subjects with a score, 422 families, 913 with
head motion), not copies of the lab's files.
