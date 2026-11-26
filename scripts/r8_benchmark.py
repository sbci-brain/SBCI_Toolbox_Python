"""The prediction benchmark with other atlases and without smoothing (docs/RESULTS.md, notebook 03).

    python scripts/r8_benchmark.py data      # region matrices of the notebook's 300 subjects
    python scripts/r8_benchmark.py predict   # the notebook's procedure on them, Schaefer-200 again

Three feature sets beside notebooks/prediction.ipynb's Schaefer-200, each made the regions' way --
the region pairs' masses, logged with an offset of 1e-9, standardised and reduced by a rank-15
PCA fitted inside each training fold -- and through the notebook's own model search, folds,
bootstrap draws and family permutations:
- Desikan-Killiany (68 regions), mass, from the smoothed connectome;
- HCP-MMP 1.0 (360 regions, the bundled HCPMMP1), mass, from the smoothed connectome;
- the smoothing control: Desikan-Killiany from the streamline endpoints themselves, each
  streamline counted between the regions of its two endpoints' nearest vertices, those with an
  endpoint on the medial wall dropped as the masked smoothing drops their mass, both directions
  counted alike and the whole scaled to sum to one, as a mass matrix does.
Counts only; the family table is restricted HCP data.

It reads the prediction notebook's data where ``scripts/prediction_data.py`` wrote them (its
``ROOT``, ``SC`` and ``OUT``), and ``data`` writes ``benchmark_atlas.npz`` beside them, which
``predict`` reads. ``data`` reads the 300 SC files in ``SLURM_CPUS_PER_TASK`` processes (eight
outside a job), about a minute on sixteen cores; ``predict`` reruns the procedure for 500
family permutations in each of six tests: a batch job. docs/RESULTS.md and
notebooks/03_cohort.ipynb (section 7) quote the run that gave the numbers they record.
"""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import csv
import sys
import time

import numpy as np
from prediction_data import OUT as DATA
from prediction_data import ROOT, SC

BENCHMARK = DATA / "benchmark_atlas.npz"  # what data writes and predict reads
FOLDS, RANK = 5, 15


def read_sample():
    with open(DATA / "sample.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return np.array([row["subject"] for row in rows]), np.array([int(row["fold"]) for row in rows])


def one_subject(subject):
    import sbci

    connectome = sbci.load(SC / f"{subject}_sc.h5")
    out = {}
    for key, atlas in (("desikan", "Desikan"), ("hcpmmp", "HCPMMP1")):
        out[key] = connectome.to_atlas(atlas)  # mass
    desikan = sbci.load_atlas("Desikan")
    labels = np.asarray(desikan.labels)
    ends = connectome.endpoints
    a, b = labels[ends.global_vertex_in], labels[ends.global_vertex_out]
    keep = (
        (a > 0)
        & (b > 0)
        & connectome.mask[ends.global_vertex_in]
        & connectome.mask[ends.global_vertex_out]
    )
    n = desikan.n_regions
    counts = (
        np.bincount((a[keep] - 1) * n + (b[keep] - 1), minlength=n * n).reshape(n, n).astype(float)
    )
    counts = counts + counts.T  # both directions alike
    out["counts"] = counts / counts.sum()
    out["kept"] = float(keep.mean())
    return out


def data():
    from joblib import Parallel, delayed

    subjects, _ = read_sample()
    start = time.time()
    results = Parallel(n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))(
        delayed(one_subject)(s) for s in subjects
    )
    saved = {"subjects": subjects}
    for key in ("desikan", "hcpmmp", "counts"):
        n = results[0][key].shape[0]
        upper = np.triu_indices(n, 1)
        saved[key] = np.vstack([r[key][upper] for r in results])
        saved[key + "_within"] = np.vstack([np.diagonal(r[key]) for r in results])
    kept = np.array([r["kept"] for r in results])
    np.savez_compressed(BENCHMARK, kept=kept, **saved)
    print(
        f"{subjects.size} subjects in {time.time() - start:.0f}s: Desikan "
        f"{saved['desikan'].shape[1]:,} pairs, HCP-MMP {saved['hcpmmp'].shape[1]:,}; the counts "
        f"keep {kept.min():.1%} to {kept.max():.1%} of the "
        f"streamlines (median {np.median(kept):.1%})",
        flush=True,
    )
    for key in ("desikan", "hcpmmp", "counts"):
        print(f"  {key}: {np.mean(saved[key] == 0):.1%} of the region pairs zero", flush=True)
    # the control against the smoothed matrix it controls for
    r = [
        np.corrcoef(np.log10(x + 1e-9), np.log10(y + 1e-9))[0, 1]
        for x, y in zip(saved["desikan"], saved["counts"], strict=True)
    ]
    print(
        f"  Desikan smoothed against counts, logged, per subject: r = {min(r):.3f} to {max(r):.3f} "
        f"(median {np.median(r):.3f})",
        flush=True,
    )


def predict_all():
    # --- the notebook's cells 3, 5 and 7, as committed (notebooks/prediction.ipynb) ---------------
    from joblib import Parallel, delayed
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    subjects, fold = read_sample()
    with open(ROOT / "open_access_traits.csv", newline="") as handle:
        traits = {row["subject"]: row for row in csv.DictReader(handle)}
    with open(ROOT / "restricted" / "families.csv", newline="") as handle:
        family_of = {row["subject"]: row["group"] for row in csv.DictReader(handle)}
    family = np.unique([family_of[s] for s in subjects], return_inverse=True)[1]
    del family_of
    men = np.array([traits[s]["sex"] == "M" for s in subjects], dtype=int)
    pmat = np.array([float(traits[s]["fluid_intelligence_pmat24"]) for s in subjects])
    BAND = {"22-25": 23.5, "26-30": 28.0, "31-35": 33.0, "36+": 37.0}
    age = np.array([BAND[traits[s]["age_bin"]] for s in subjects])
    covariates = np.load(DATA / "covariates.npz")
    assert (covariates["subjects"] == subjects).all()
    head = np.column_stack([covariates["brain_volume"], covariates["streamlines"]])

    position = {subject: i for i, subject in enumerate(subjects)}
    component_scores = []
    for k in range(FOLDS):
        fit = np.load(DATA / f"fold{k}.npz")
        scores = np.empty((subjects.size, RANK))
        scores[[position[s] for s in fit["train"]]] = fit["train_scores"]
        scores[[position[s] for s in fit["test"]]] = fit["test_scores"]
        component_scores.append(scores)

    def region_scores(values, train, standardise=True):
        steps = [StandardScaler()] if standardise else []
        return (
            make_pipeline(*steps, PCA(n_components=RANK, random_state=0))
            .fit(values[train])
            .transform(values)
        )

    class First(BaseEstimator, TransformerMixin):
        def __init__(self, k=RANK, n=RANK):
            self.k, self.n = k, n

        def fit(self, x, y=None):
            self.n_features_in_ = x.shape[1]
            return self

        def transform(self, x):
            return np.hstack([x[:, : self.k], x[:, self.n :]])

    COMPONENTS = [1, 2, 3, 5, 8, 10, 15]
    PENALTY = {
        "sex": {"logisticregression__C": np.logspace(-3, 2, 6)},
        "pmat": {"ridge__alpha": np.logspace(-1, 5, 7)},
    }

    def estimator(target):
        return LogisticRegression(max_iter=10_000) if target == "sex" else Ridge()

    def predict(scores, target, extra, y, n_jobs=-1):
        predicted = np.empty(y.size)
        for k in range(FOLDS):
            train, test = fold != k, fold == k
            if scores is None:
                pipeline, grid, x = (
                    make_pipeline(StandardScaler(), estimator(target)),
                    PENALTY[target],
                    extra,
                )
            else:
                pipeline = make_pipeline(First(), StandardScaler(), estimator(target))
                grid, x = {"first__k": COMPONENTS, **PENALTY[target]}, np.hstack([scores[k], extra])
            search = GridSearchCV(
                pipeline,
                grid,
                cv=GroupKFold(n_splits=4),
                n_jobs=n_jobs,
                scoring="roc_auc" if target == "sex" else "r2",
            )
            search.fit(x[train], y[train], groups=family[train])
            predicted[test] = (
                search.predict_proba(x[test])[:, 1] if target == "sex" else search.predict(x[test])
            )
        return predicted

    def pearson(y, predicted):
        return float(np.corrcoef(y, predicted)[0, 1])

    def per_fold(metric, y, predicted):
        return float(np.mean([metric(y[fold == k], predicted[fold == k]) for k in range(FOLDS)]))

    rng = np.random.default_rng(0)
    groups = [
        [np.flatnonzero(family == f) for f in np.unique(family[fold == k])] for k in range(FOLDS)
    ]
    DRAWS = [
        [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]) for g in groups]
        for _ in range(2000)
    ]

    def interval(metric, y, first, second=None):
        def at(draw, predicted):
            return np.mean([metric(y[index], predicted[index]) for index in draw])

        values = [
            at(draw, first) - (at(draw, second) if second is not None else 0.0) for draw in DRAWS
        ]
        return np.percentile(values, [2.5, 97.5])

    # --- the feature sets: the notebook's two, and the three new ---------------------------------
    atlas = np.load(DATA / "atlas.npz")
    assert (atlas["subjects"] == subjects).all()
    new = np.load(BENCHMARK)
    assert (new["subjects"] == subjects).all()
    SCORES = {"continuous": component_scores}
    features = {
        "Schaefer-200": atlas["schaefer200"],
        "Desikan-Killiany (68)": new["desikan"],
        "HCP-MMP (360)": new["hcpmmp"],
        "Desikan-Killiany, unsmoothed counts": new["counts"],
    }
    for name, masses in features.items():
        logged = np.log10(masses + 1e-9)
        SCORES[name] = [region_scores(logged, fold != k) for k in range(FOLDS)]
        print(
            f"{name}: {masses.shape[1]:,} region pairs a subject, "
            f"{np.mean(masses == 0):.1%} of them zero",
            flush=True,
        )

    none = np.empty((subjects.size, 0))
    demographic = np.column_stack([men, age, head])
    results, predicted = {}, {}
    for target, y, metric, extra, label in (
        ("sex", men, roc_auc_score, head, "AUC"),
        ("pmat", pmat, pearson, demographic, "r"),
    ):
        y_name = "sex" if target == "sex" else "fluid intelligence"
        base = predict(None, target, extra, y)
        predicted[target, "covariates"] = base
        value, (low, high) = per_fold(metric, y, base), interval(metric, y, base)
        print(
            f"{y_name}, covariates alone: {label} {value:.3f} ({low:.3f} to {high:.3f})", flush=True
        )
        for name in SCORES:
            for with_covariates in (False, True):
                p = predict(SCORES[name], target, extra if with_covariates else none, y)
                key = (target, name + (", with covariates" if with_covariates else ""))
                predicted[key] = p
                value, (low, high) = per_fold(metric, y, p), interval(metric, y, p)
                results[key] = (value, low, high)
                print(
                    f"{y_name}, {key[1]}: {label} {value:.3f} ({low:.3f} to {high:.3f})", flush=True
                )
        for first, second in (
            ("Desikan-Killiany (68)", "Schaefer-200"),
            ("HCP-MMP (360)", "Schaefer-200"),
            ("Desikan-Killiany, unsmoothed counts", "Desikan-Killiany (68)"),
            ("Desikan-Killiany (68)", "continuous"),
            ("HCP-MMP (360)", "continuous"),
        ):
            a, b = predicted[target, first], predicted[target, second]
            difference = per_fold(metric, y, a) - per_fold(metric, y, b)
            low, high = interval(metric, y, a, b)
            print(
                f"  {y_name}: {first} less {second}: {label} {difference:+.3f} "
                "(paired 95% interval "
                f"{low:+.3f} to {high:+.3f})",
                flush=True,
            )

    # --- permutation tests, as the notebook's section 8 -------------------------------------------
    members = [np.flatnonzero(family == f) for f in range(family.max() + 1)]

    def family_permutation(rng):
        order = np.arange(subjects.size)
        for size in sorted({len(m) for m in members}):
            same = [m for m in members if len(m) == size]
            for onto, source in zip(same, rng.permutation(len(same)), strict=True):
                order[onto] = same[source]
        return order

    PERMUTATIONS = 500
    orders = [family_permutation(np.random.default_rng(1000 + i)) for i in range(PERMUTATIONS)]
    for name in ("Desikan-Killiany (68)", "HCP-MMP (360)", "Desikan-Killiany, unsmoothed counts"):
        runs = Parallel(n_jobs=-1)(
            delayed(predict)(SCORES[name], "pmat", none, pmat[order], 1) for order in orders
        )
        r = np.array(
            [per_fold(pearson, pmat[order], p) for order, p in zip(orders, runs, strict=True)]
        )
        observed = results["pmat", name][0]
        print(
            f"fluid intelligence, {name}, under the null: r {r.mean():+.3f} on average, "
            f"sd {r.std():.3f}; observed {observed:.3f}, permutation p "
            f"{(1 + np.sum(r >= observed)) / (1 + PERMUTATIONS):.3f}",
            flush=True,
        )
    design = np.column_stack([np.ones(subjects.size), head])
    baseline = per_fold(roc_auc_score, men, predicted["sex", "covariates"])

    def added(parts, order):
        p = predict([fitted + rest[order] for fitted, rest in parts], "sex", head, men, n_jobs=1)
        return per_fold(roc_auc_score, men, p) - baseline

    for name in ("Desikan-Killiany (68)", "HCP-MMP (360)", "Desikan-Killiany, unsmoothed counts"):
        parts = []
        for fold_scores in SCORES[name]:
            fitted = design @ np.linalg.lstsq(design, fold_scores, rcond=None)[0]
            parts.append((fitted, fold_scores - fitted))
        chance = np.array(Parallel(n_jobs=-1)(delayed(added)(parts, order) for order in orders))
        observed = results["sex", name + ", with covariates"][0] - baseline
        print(
            f"sex, {name} added to head size: AUC {observed:+.3f}, by chance "
            f"{chance.mean():+.3f} on average (sd {chance.std():.3f}); permutation p "
            f"{(1 + np.sum(chance >= observed)) / (1 + PERMUTATIONS):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    commands = {"data": data, "predict": predict_all}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit("python scripts/r8_benchmark.py data, then predict")
    commands[sys.argv[1]]()
