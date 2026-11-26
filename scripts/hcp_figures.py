"""Draw the documentation figures from the HCP Young Adult example cohort.

    python scripts/hcp_figures.py hcp-ya docs/figures \
        [--skip-cohort | --only-cohort | --surfaces-only | --only-recovery | --only-migration]
        [--anatomy /path/to/the/first/subject's/pipeline/directory]
        [--full-cohort DIR --traits CSV [--groups CSV] [--covariates CSV] [--rank 20]
         [--candidates 1] [--full-fc FCDIR]]
        [--no-conseal] [--dataset NAME] [--device gpu]

The cohort directory is what ``sbci download hcp-ya`` writes, or what
``tools/build_hcp_cohort.py`` builds: ``manifest.csv`` (``subject`` and, where
the cohort has them, ``sex`` and ``age_bin``) and one ``<subject>_sc.h5``,
with endpoints, per subject, plus ``<subject>_fc.h5`` where there is FC
(``tools/build_hcp_fc.py``). The coupling figure needs the FC, and the
warp-migration figure the first subject's own FreeSurfer sulcal depth and
registered spheres from its pipeline directory (``--anatomy``); without them
each is skipped. Titles say HCP Young Adult unless ``--dataset`` names
another. Every surface is drawn on fsaverage.

The single-subject figures take a few minutes. The cohort figures register
every subject with ENCORE and ConSEAL (``--no-conseal`` leaves ConSEAL out),
about two and a half hours for the eleven on eight cores, most of it
ConSEAL's thirty iterations a subject, before PORTING.md item 36 about halved
ConSEAL's time; run this in a batch job. ``--device gpu``
registers them on a CUDA GPU instead (USAGE.md, *Running the alignments on a GPU*).
"""

from __future__ import annotations

import argparse
import csv
import sys
import textwrap
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import (  # noqa: E402
    BLUE,
    DISPLAY_ENGINE,
    DISPLAY_MESH,
    INK,
    MUTED,
    ORANGE,
    SEED,
    SEED_SIZE,
    SURFACE_RAMP,
    TITLE_SIZE,
    VIEWS,
    angles,
    known_warp,
    region_matrix,
    rendered_map,
    resmoothed,
    save,
    smoothing_panels,
    spherical_kernel,
)

import sbci  # noqa: E402
from sbci import render  # noqa: E402
from sbci.plotting import display_mesh  # noqa: E402
from sbci.smoothing import Endpoints  # noqa: E402

#: The cohort's name in figure titles; ``--dataset`` sets another.
DATASET = "HCP Young Adult"


def load_cohort(directory: Path):
    """The subjects in manifest order, and their FC paths.

    A path is ``None`` where the subject has no FC.
    """
    rows = list(csv.DictReader(open(directory / "manifest.csv")))
    subjects = [sbci.load(directory / f"{row['subject']}_sc.h5") for row in rows]
    functional = [
        path if (path := directory / f"{row['subject']}_fc.h5").exists() else None for row in rows
    ]
    return subjects, functional


def subset(endpoints: Endpoints, index: np.ndarray) -> Endpoints:
    """The streamlines at ``index``, positions included."""
    fields = {name: getattr(endpoints, name)[index] for name in ("surf_in", "surf_out")}
    fields.update({name: getattr(endpoints, name)[index] for name in ("vtx_in", "vtx_out")})
    for name in ("tri_in", "tri_out", "bary_in", "bary_out"):
        value = getattr(endpoints, name)
        fields[name] = None if value is None else value[index]
    return Endpoints(n_per_hemi=endpoints.n_per_hemi, **fields)


# --- one subject ---------------------------------------------------------------------


def seed_profile(out: Path, cc) -> None:
    profile = cc.seed(vertex=SEED)
    profile = profile / profile.max()
    figure = rendered_map(
        profile, threshold=0.02, vmin=0.02, vmax=1.0, markers=[(0, [SEED], ORANGE, SEED_SIZE)]
    )
    figure.suptitle(
        f"Where one vertex connects to: an {DATASET} subject's density of streamlines between "
        f"vertex {SEED}\n(orange dot, left temporal cortex) and every other vertex, relative to "
        "the strongest",
        fontsize=TITLE_SIZE,
        y=1.11,
    )
    save(figure, out, "seed_profile.png")


def coupling(out: Path, subjects, functional) -> None:
    """The global coupling map, averaged over the subjects that have FC."""
    maps = [
        sc.coupling(sbci.load(path)) for sc, path in zip(subjects, functional, strict=True) if path
    ]
    with warnings.catch_warnings():  # the medial wall is NaN in every subject
        warnings.simplefilter("ignore", RuntimeWarning)
        values = np.nanmean(np.array(maps), axis=0)
    print(f"  coupling: {len(maps)} subjects, mean {np.nanmean(values):.3f}", flush=True)
    figure = coupling_plot(values, subjects[0])
    figure.suptitle(
        f"Structure-function coupling in {len(maps)} {DATASET} subjects: at each vertex, the "
        "cosine similarity\nof its SC and FC profiles, averaged over the subjects",
        fontsize=TITLE_SIZE,
        y=1.11,
    )
    save(figure, out, "coupling.png")


def smoothing_power(out: Path, cc, others=()) -> None:
    """Two random halves of one subject's streamlines, against each other and against others.

    ``others``, the cohort's other subjects, give the baseline: how far the same vertex
    in another subject agrees with this one's, smoothed alike. Half A against all of the
    streamlines is printed too, but it compares a set with a whole that holds it, so it
    is close to 1 by construction.
    """
    from sbci.atlas import cortex_mask

    ends = cc.endpoints
    rng = np.random.default_rng(0)
    order = rng.permutation(ends.n_streamlines)
    halves = (np.sort(order[: ends.n_streamlines // 2]), np.sort(order[ends.n_streamlines // 2 :]))
    draws = [subset(ends, index) for index in halves]
    t = time.time()
    smoothed = [resmoothed(cc, draw) for draw in draws]
    print(
        f"  two halves of {ends.n_streamlines:,} streamlines re-smoothed in {time.time() - t:.0f}s"
    )
    subjects = [smoothed[0], smoothed[1], cc]
    labels = [
        f"half A, {halves[0].size:,} streamlines",
        f"half B, {halves[1].size:,} streamlines",
        f"all {ends.n_streamlines:,} streamlines",
    ]
    cortex = cortex_mask()

    def partners(endpoints):
        first = endpoints.vtx_in + endpoints.n_per_hemi * endpoints.surf_in.astype(np.int64)
        second = endpoints.vtx_out + endpoints.n_per_hemi * endpoints.surf_out.astype(np.int64)
        return np.r_[second[first == SEED], first[second == SEED]]

    partner = [partners(draws[0]), partners(draws[1]), partners(ends)]
    counts = [np.bincount(p, minlength=cc.n_vertices) for p in partner]
    smooth = [s.seed(vertex=SEED) for s in subjects]
    smooth = [values / values.max() for values in smooth]

    def correlation(a, b):
        return round(float(np.corrcoef(a[cortex], b[cortex])[0, 1]), 2) + 0.0

    r_raw = correlation(counts[0], counts[1])
    r_smooth = correlation(smooth[0], smooth[1])
    r_all = correlation(smooth[0], smooth[2])
    between = [correlation(smooth[2], other.seed(vertex=SEED)) for other in others]
    touching = [int(p.size) for p in partner]
    # how many streamlines end at each vertex, against how many touch the seed
    ended = np.bincount(
        np.r_[
            ends.vtx_in + ends.n_per_hemi * ends.surf_in.astype(np.int64),
            ends.vtx_out + ends.n_per_hemi * ends.surf_out.astype(np.int64),
        ],
        minlength=cc.n_vertices,
    )
    print(
        f"  more streamlines than touch vertex {SEED} end at "
        f"{(ended[cortex] > touching[2]).mean():.1%} of the cortical vertices",
        flush=True,
    )
    print(
        f"  vertex {SEED}: {touching} streamlines touch it; r between halves: raw {r_raw:.2f}, "
        f"smoothed {r_smooth:.2f}; half A against all: {r_all:.2f}; all against the same "
        f"vertex in {len(between)} other subjects: {sorted(between)}",
        flush=True,
    )
    baseline = (
        f";\nthe same vertex in the other {len(between)} subjects agrees with this one's at "
        f"r = {min(between):.2f} to {max(between):.2f}."
        if between
        else "."
    )

    smoothing_panels(
        out,
        cortex,
        partner,
        touching,
        smooth,
        labels,
        "Smoothing: from a scatter of endpoints to a map you can compare\n"
        f"vertex {SEED} (orange dot) in two random halves of one {DATASET} subject's "
        "streamlines, left hemisphere",
        f"The two halves agree across the cortex at r = {r_raw:.2f} as raw counts and "
        f"r = {r_smooth:.2f} once smoothed" + baseline,
    )


#: The known warp of the recovery figures: a random tangent field of harmonic
#: order WARP_ORDER, scaled so that its largest displacement is WARP_AMPLITUDE
#: radians; and the order of the tangent basis ENCORE searches over.
WARP_ORDER, WARP_AMPLITUDE, ENCORE_ORDER = 4, 0.07, 6


def known_warp_experiment(subject) -> dict:
    """Deform a real subject's endpoints by a known smooth warp and register back with ENCORE.

    The undeformed copy is the subject's own endpoints through the package's
    smoother, so that the deformation is the only difference between the two.
    Shared by the recovery figure and the warp-migration figure.
    """
    from sbci.alignment import Encore, MeshQuery, _hemisphere_grids, normalize_rows
    from sbci.conseal import EndpointConnectome, default_grids

    lh, rh = default_grids()
    rng = np.random.default_rng(7)

    lh_true, rh_true = (known_warp(grid, rng, WARP_AMPLITUDE) for grid in default_grids(WARP_ORDER))
    reference = resmoothed(subject, subject.endpoints)
    carrier = EndpointConnectome.from_endpoints(subject.endpoints, lh, rh)
    original = carrier.positions()
    carrier.warp(lh_true, rh_true)
    deformed = resmoothed(subject, carrier.to_endpoints())
    moved = EndpointConnectome.from_endpoints(deformed.endpoints, lh, rh).positions()
    before = np.r_[angles(original[0], moved[0]), angles(original[1], moved[1])]

    t = time.time()
    grids, rotations = _hemisphere_grids(ENCORE_ORDER, return_rotations=True)
    engine = Encore(*grids, max_iterations=100)
    fixed = engine.root(reference.dense())
    trace = [float(((fixed - engine.root(deformed.dense())) ** 2 * engine.area_product).sum())]
    _, lh_warp, rh_warp, _ = engine.register(
        fixed, deformed.dense(), target_is_root=True, callback=lambda _i, c: trace.append(float(c))
    )
    warped = (lh_warp.vertices @ rotations[0], rh_warp.vertices @ rotations[1])
    fixed_points = []
    ends = (carrier.hemisphere_in, carrier.hemisphere_out)
    for points, hemispheres in zip(moved, ends, strict=True):
        placed = np.empty_like(points)
        for side, grid in enumerate((lh, rh)):
            pick = np.asarray(hemispheres) == side
            weights, indices = MeshQuery(normalize_rows(warped[side]), grid.faces).query(
                points[pick]
            )
            placed[pick] = normalize_rows(np.einsum("nk,nkj->nj", weights, grid.vertices[indices]))
        fixed_points.append(placed)
    after = np.r_[angles(original[0], fixed_points[0]), angles(original[1], fixed_points[1])]
    print(
        f"  ENCORE in {time.time() - t:.0f}s: {before.mean():.2f} -> {after.mean():.2f} "
        f"deg, cost {trace[0]:.4f} -> {trace[-1]:.4f} in {len(trace) - 1} steps",
        flush=True,
    )
    return {
        "grids": (lh, rh),
        "true": (lh_true, rh_true),
        "deformed": deformed,
        "original": original,
        "before": before,
        "after_encore": after,
        "encore": (lh_warp, rh_warp),
        "rotations": rotations,
        "trace": np.asarray(trace),
    }


def alignment_recovery(out: Path, subject, experiment: dict | None = None) -> None:
    """How far the endpoints still are from where they started, after each method."""
    from sbci.atlas import cortex_mask
    from sbci.smoothing import endpoint_positions

    experiment = known_warp_experiment(subject) if experiment is None else experiment
    original, before = experiment["original"], experiment["before"]
    after_encore, trace = experiment["after_encore"], experiment["trace"]

    t = time.time()
    # at the defaults: the paper's settings, its kernel's width and the stopping floor; with
    # halvings=0, the descent as it ran for the published figure, before PORTING.md item 42
    # halved a step that would raise the cost or fold (drop it for today's default)
    conseal = sbci.endpoints_align([subject, experiment["deformed"]], template=0, halvings=0)
    back = endpoint_positions(conseal.aligned_endpoints(1))
    after_conseal = np.r_[angles(original[0], back[0]), angles(original[1], back[1])]
    print(
        f"  ConSEAL in {time.time() - t:.0f}s, {len(conseal.costs[1]) - 1} iterations: "
        f"{before.mean():.2f} -> {after_conseal.mean():.2f} deg",
        flush=True,
    )

    # Where the endpoints still are, vertex by vertex: the mean over the
    # endpoints that started at each vertex.
    endpoints = subject.endpoints
    vertex = np.r_[
        endpoints.vtx_in + endpoints.n_per_hemi * endpoints.surf_in.astype(np.int64),
        endpoints.vtx_out + endpoints.n_per_hemi * endpoints.surf_out.astype(np.int64),
    ]
    n_vertices = 2 * endpoints.n_per_hemi
    counts = np.bincount(vertex, minlength=n_vertices)

    def per_vertex(values):
        sums = np.bincount(vertex, weights=values, minlength=n_vertices)
        return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)

    stages = (
        ("as deformed", before, MUTED),
        ("after ENCORE", after_encore, BLUE),
        ("after ConSEAL", after_conseal, ORANGE),
    )
    display = display_mesh(DISPLAY_MESH)
    vertices, faces = display.geometries["inflated"][0], display.faces[0]
    cortex = cortex_mask()
    on_cortex = np.nan_to_num(display.interpolate(cortex.astype(float))[0]) > 0.5
    grey = render.shade(display.sulc[0], on_cortex)
    vmax = float(np.ceil(np.nanpercentile(per_vertex(before), 98) * 2) / 2)

    figure = plt.figure(figsize=(15, 9.6), layout="constrained")
    top, bottom = figure.subfigures(2, 1, height_ratios=[1.2, 1.0])
    axes = top.subplots(1, 3)
    for axis, (label, values, _color) in zip(axes, stages, strict=True):
        surface = display.interpolate(np.where(cortex, per_vertex(values), np.nan))[0]
        rgb = render.colour(surface, grey, "Reds", 0.0, vmax)
        image = render.render_view(vertices, faces, rgb, "lateral", "L")
        axis.imshow(render.trim(image), interpolation="lanczos")
        axis.set_axis_off()
        axis.set_title(f"{label}: mean {values.mean():.2f} deg", fontsize=13)
    bar = top.colorbar(
        ScalarMappable(norm=Normalize(0.0, vmax), cmap="Reds"),
        ax=axes.tolist(),
        shrink=0.7,
        pad=0.02,
    )
    bar.set_label("degrees from where the endpoints started", fontsize=11)
    bar.outline.set_visible(False)

    left, right = bottom.subplots(1, 2)
    bins = np.linspace(0, max(3.0, vmax), 61)
    for label, values, color in stages:
        left.hist(
            values,
            bins=bins,
            histtype="step",
            linewidth=2,
            color=color,
            label=f"{label}: mean {values.mean():.2f} deg",
        )
    left.set_xlabel("distance of each endpoint from where it started (degrees)")
    left.set_ylabel("endpoints")
    left.set_title("Endpoints moved by a known warp, and put back", loc="left")
    left.legend(frameon=False)
    for values, color, label in (
        (trace, BLUE, "ENCORE"),
        (np.asarray(conseal.costs[1]), ORANGE, "ConSEAL"),
    ):
        relative = values / values[0]
        right.plot(range(len(relative)), relative, color=color, linewidth=2, label=label)
        right.annotate(
            f"{label} {relative[-1]:.2f}",
            (len(relative) - 1, relative[-1]),
            textcoords="offset points",
            xytext=(6, 0),
            va="center",
            color=color,
            fontsize=9,
        )
    right.set_xlabel("iteration")
    right.set_ylabel("cost, relative to the start")
    right.set_ylim(0, 1.05)
    right.set_title("Cost of the registration", loc="left")
    right.legend(frameon=False, loc="upper right")
    figure.suptitle(
        f"Alignment with a known answer: an {DATASET} subject's endpoints moved by a smooth "
        "warp and registered back onto the undeformed subject",
        fontsize=14,
    )
    save(figure, out, "alignment_recovery.png")


def anatomy_on_fsaverage(anatomy: Path, measure: str = "sulc") -> list:
    """The subject's own FreeSurfer map (``?h.sulc``), read at every fsaverage vertex.

    ``anatomy`` is the subject's pipeline directory: the per-vertex map on the
    subject's native surface and the FreeSurfer-registered spheres
    (``?h_sphere_freesurfer_reg.vtk``, one vertex per native vertex, in
    FreeSurfer's RAS frame like fsaverage's own sphere). Each fsaverage vertex
    takes the value of the nearest registered vertex.
    """
    import nibabel.freesurfer as fs
    from scipy.spatial import cKDTree

    from sbci.alignment import normalize_rows
    from sbci.templates import template_mesh

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from convert_surfaces import read_vtk_polydata

    maps = []
    for hemisphere, (fs_sphere, _) in zip(("lh", "rh"), template_mesh("fsaverage"), strict=True):
        values = fs.read_morph_data(str(anatomy / f"{hemisphere}.{measure}"))
        sphere, _ = read_vtk_polydata(str(anatomy / f"{hemisphere}_sphere_freesurfer_reg.vtk"))
        if len(values) != len(sphere):
            raise ValueError(
                f"{hemisphere}.{measure} has {len(values)} values, the sphere {len(sphere)}"
            )
        _, nearest = cKDTree(normalize_rows(np.asarray(sphere, dtype=np.float64))).query(fs_sphere)
        maps.append(np.asarray(values, dtype=np.float64)[nearest])
    return maps


def migration_power(out: Path, subject, experiment: dict, anatomy: Path) -> None:
    """ENCORE's warp, found on the grid, carried to fsaverage and applied to a 163,842-vertex map.

    The map is the subject's own sulcal depth from its FreeSurfer reconstruction
    (:func:`anatomy_on_fsaverage`), a measure of anatomy at fsaverage resolution
    that the tractography never sees. The known warp moves it; the migrated
    ENCORE warp puts it back.
    """
    from types import SimpleNamespace

    from sbci.alignment import MeshQuery, Warp, bundled_grid_digest, normalize_rows
    from sbci.atlas import cortex_mask
    from sbci.plotting import sulcal_depth
    from sbci.templates import migrate_warp, template_mesh

    lh_true, rh_true = experiment["true"]
    lh_warp, rh_warp = experiment["encore"]
    rotations = experiment["rotations"]
    display = display_mesh("fsaverage")
    meshes = template_mesh("fsaverage")
    queries = [MeshQuery(vertices, faces) for vertices, faces in meshes]

    def sample(fields, points):
        """A per-vertex field on the fsaverage sphere, read at other points of it."""
        out = []
        for field, at, query in zip(fields, points, queries, strict=True):
            weights, indices = query.query(normalize_rows(at))
            out.append((weights * field[indices]).sum(axis=1))
        return out

    # The subject's own sulcal depth, at fsaverage resolution.
    t = time.time()
    fc_map = anatomy_on_fsaverage(anatomy)
    print(
        f"  sulcal depth on fsaverage in {time.time() - t:.0f}s: "
        f"{fc_map[0].size:,} vertices per hemisphere, range {fc_map[0].min():.2f} to "
        f"{fc_map[0].max():.2f}",
        flush=True,
    )

    # The warps on fsaverage: the known warp, its inverse, and ENCORE's. All three are warps
    # of the bundled sphere, so they carry its digest and migrate_warp has nothing to warn of.
    t = time.time()
    bundled = bundled_grid_digest()
    to_fs = lambda lh, rh, **kw: migrate_warp(  # noqa: E731
        SimpleNamespace(lh_vertices=lh, rh_vertices=rh, grid_digest=bundled), to="fsaverage", **kw
    )
    true_fs = to_fs(lh_true.vertices, rh_true.vertices)
    inverse_fs = to_fs(lh_true.copy().invert().vertices, rh_true.copy().invert().vertices)
    encore_fs = migrate_warp(
        Warp(
            lh_warp.vertices,
            lh_warp.jacobian,
            rh_warp.vertices,
            rh_warp.jacobian,
            grid_digest=bundled,
        ),
        to="fsaverage",
        grid_rotations=rotations,
    )
    moved_map = sample(fc_map, (inverse_fs.lh_vertices, inverse_fs.rh_vertices))
    recovered_map = sample(moved_map, (encore_fs.lh_vertices, encore_fs.rh_vertices))
    sphere = [vertices for vertices, _ in meshes]
    deformation = [angles(sphere[0], true_fs.lh_vertices), angles(sphere[1], true_fs.rh_vertices)]
    found = [angles(sphere[0], encore_fs.lh_vertices), angles(sphere[1], encore_fs.rh_vertices)]
    residual = [
        angles(true_fs.lh_vertices, encore_fs.lh_vertices),
        angles(true_fs.rh_vertices, encore_fs.rh_vertices),
    ]
    lh_grid, _ = experiment["grids"]
    on_grid = angles(lh_grid.vertices, normalize_rows(lh_warp.vertices @ rotations[0]))

    def correlation(a, b):
        keep = np.isfinite(a) & np.isfinite(b)
        return float(np.corrcoef(a[keep], b[keep])[0, 1])

    both = lambda maps: np.concatenate(maps)  # noqa: E731
    r_moved = correlation(both(moved_map), both(fc_map))
    r_back = correlation(both(recovered_map), both(fc_map))
    print(
        f"  migrated in {time.time() - t:.0f}s: deformation "
        f"{np.concatenate(deformation).mean():.2f} deg on fsaverage; ENCORE's warp "
        f"{np.concatenate(residual).mean():.2f} deg from the true one there "
        f"({residual[0].mean():.3f} on the left, {residual[1].mean():.3f} on the right); "
        f"map r {r_moved:.3f} moved, {r_back:.3f} put back",
        flush=True,
    )

    # Draw: the map's three states above, the warps below, left hemisphere.
    cortex = cortex_mask()
    on_cortex = np.nan_to_num(display.interpolate(cortex.astype(float))[0]) > 0.5
    vertices, faces = display.geometries["inflated"][0], display.faces[0]
    grey = render.shade(display.sulc[0], on_cortex)
    grid_surface = sbci.load_surface("inflated").hemisphere("L")
    grid_vertices = np.asarray(grid_surface.vertices, dtype=np.float64)
    half = cortex.size // 2
    grid_grey = render.shade(np.where(cortex[:half], sulcal_depth()[:half], 0.0), cortex[:half])
    vmax_map = float(np.ceil(np.nanpercentile(np.abs(fc_map[0][on_cortex]), 98) * 4) / 4)
    vmax_warp = float(np.ceil(np.nanpercentile(deformation[0], 99) * 2) / 2)

    figure = plt.figure(figsize=(15, 9.8), layout="constrained")
    top, bottom = figure.subfigures(2, 1)
    axes = top.subplots(1, 3)
    # The map itself, then what the known warp and the carried warp leave of it: the
    # difference from the original, which the eye cannot read off two near-identical maps.
    moved_diff = moved_map[0] - fc_map[0]
    back_diff = recovered_map[0] - fc_map[0]
    vmax_diff = float(np.ceil(np.nanpercentile(np.abs(moved_diff[on_cortex]), 98) * 4) / 4)
    panels = (
        (
            fc_map[0],
            vmax_map,
            "the subject's own sulcal depth (FreeSurfer)\non fsaverage, 163,842 vertices",
        ),
        (
            moved_diff,
            vmax_diff,
            f"moved by the known warp: change from the original\n(r = {r_moved:.2f} with it)",
        ),
        (
            back_diff,
            vmax_diff,
            "put back by ENCORE's warp carried from the grid:\n"
            f"change from the original (r = {r_back:.2f} with it)",
        ),
    )
    for axis, (values, vmax, label) in zip(axes, panels, strict=True):
        shown = np.where(on_cortex, values, np.nan)
        rgb = render.colour(shown, grey, "PuOr_r", -vmax, vmax, 0.0, True)
        image = render.render_view(vertices, faces, rgb, "lateral", "L")
        axis.imshow(render.trim(image), interpolation="lanczos")
        axis.set_axis_off()
        axis.set_title(label, fontsize=12)
    for ax, vmax, label in (
        (axes[:1], vmax_map, "sulcal depth (FreeSurfer sulc; deep is positive)"),
        (axes[1:], vmax_diff, "change in sulcal depth"),
    ):
        bar = top.colorbar(
            ScalarMappable(norm=Normalize(-vmax, vmax), cmap="PuOr_r"),
            ax=list(ax),
            shrink=0.7,
            pad=0.02,
        )
        bar.set_label(label, fontsize=11)
        bar.outline.set_visible(False)

    axes = bottom.subplots(1, 3)
    warps = (
        (
            grid_vertices,
            grid_surface.faces,
            grid_grey,
            on_grid,
            f"ENCORE's warp on the grid, 5,124 vertices\n(mean {on_grid.mean():.2f} deg)",
        ),
        (
            vertices,
            faces,
            grey,
            found[0],
            "the same warp carried to fsaverage, 163,842 vertices\n"
            f"(mean {found[0].mean():.2f} deg)",
        ),
        (
            vertices,
            faces,
            grey,
            deformation[0],
            f"the known warp on fsaverage (mean {deformation[0].mean():.2f} deg);\n"
            f"ENCORE's is {residual[0].mean():.2f} deg from it",
        ),
    )
    for axis, (mesh_vertices, mesh_faces, shading, values, label) in zip(axes, warps, strict=True):
        rgb = render.colour(values, shading, "Reds", 0.0, vmax_warp)
        image = render.render_view(mesh_vertices, mesh_faces, rgb, "lateral", "L")
        axis.imshow(render.trim(image), interpolation="lanczos")
        axis.set_axis_off()
        axis.set_title(label, fontsize=12)
    bar = bottom.colorbar(
        ScalarMappable(norm=Normalize(0.0, vmax_warp), cmap="Reds"),
        ax=axes.tolist(),
        shrink=0.7,
        pad=0.02,
    )
    bar.set_label("displacement (degrees)", fontsize=11)
    bar.outline.set_visible(False)
    figure.suptitle(
        "Carrying a warp between templates: a warp found from connectivity on 5,124 vertices, "
        "restated on fsaverage, puts a 163,842-vertex map back",
        fontsize=14,
    )
    save(figure, out, "migration_power.png")


# --- the cohort ----------------------------------------------------------------------


def cohort_figures(out: Path, subjects, conseal: bool = True, device: str = "cpu") -> None:
    """The alignment of the example subjects, registered on ``device``.

    Ten or eleven subjects are too few to ask a question of, so the example cohort
    illustrates alignment only; the analysis is drawn from the full cohort
    (:func:`cohort_trait`).
    """

    # Alignment: ENCORE on the densities, ConSEAL on the endpoints, and how alike
    # the subjects are before and after.
    def similarity(matrices):
        data = np.stack([np.asarray(m, dtype=np.float32).ravel() for m in matrices])
        r = np.corrcoef(data)
        return r[np.triu_indices(len(matrices), 1)]

    # One smoother for everything compared: the subjects' endpoints through the
    # package's kernel. The pipeline's stored densities differ from that by more
    # than a small warp changes them, which would make any comparison across the
    # two unfair (see alignment_recovery).
    t = time.time()
    smoothed = [resmoothed(subject, subject.endpoints) for subject in subjects]
    print(f"  re-smoothed {len(subjects)} subjects in {time.time() - t:.0f}s", flush=True)
    before = similarity([s.data for s in smoothed])
    t = time.time()
    encore = sbci.align(smoothed, max_iterations=10, backtracks=4, device=device)
    from sbci.grid import to_condensed

    aligned_encore = [to_condensed(np.asarray(d)) for d in encore.aligned]
    after_encore = similarity(aligned_encore)
    print(
        f"  ENCORE on {len(subjects)} subjects in {time.time() - t:.0f}s: "
        f"mean pairwise correlation {before.mean():.4f} -> {after_encore.mean():.4f}",
        flush=True,
    )
    after_conseal = None
    conseal_costs = None
    if conseal:
        # ConSEAL onto its own Karcher median, as ENCORE is. Until October 2026 the
        # median stopped on the subject it started from, through rounding rather
        # than geometry (PORTING.md item 9), and this figure registered onto the
        # mean of the square-root densities instead.
        from sbci.conseal import EndpointConnectome, default_grids

        lh, rh = default_grids()
        carriers = [EndpointConnectome.from_endpoints(s.endpoints, lh, rh) for s in subjects]
        t = time.time()
        # at the defaults, up to thirty iterations a subject; halvings=0 as the published
        # figure ran, before PORTING.md item 42 halved a step that would rise or fold
        registration = sbci.endpoints_align(carriers, max_iterations=30, device=device, halvings=0)
        print(
            "  ConSEAL iterations per subject: "
            + ", ".join(str(len(trace) - 1) for trace in registration.costs),
            flush=True,
        )
        # The plain-sum cost of two unit square-root densities is 2 - 2 cos(angle).
        start = np.array([trace[0] for trace in registration.costs])
        angles = np.degrees(np.arccos(np.clip(1 - start / 2, -1.0, 1.0)))
        print(
            f"  ConSEAL's median lies {angles.min():.2f} to {angles.max():.2f} degrees "
            "from the subjects",
            flush=True,
        )
        aligned = [
            resmoothed(subject, registration.aligned_endpoints(i)).data
            for i, subject in enumerate(subjects)
        ]
        after_conseal = similarity(aligned)
        conseal_costs = registration.costs
        print(
            f"  ConSEAL on {len(subjects)} subjects in {time.time() - t:.0f}s: "
            "mean pairwise correlation "
            f"{before.mean():.4f} -> {after_conseal.mean():.4f}",
            flush=True,
        )

    figure, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for trace in encore.traces:
        relative = np.asarray(trace) / trace[0]
        left.plot(range(len(relative)), relative, color=BLUE, linewidth=1.2, alpha=0.8)
    if conseal_costs is not None:
        for trace in conseal_costs:
            trace = np.asarray(trace)
            if trace.size > 1 and trace[0] > 0:
                left.plot(
                    range(trace.size), trace / trace[0], color=ORANGE, linewidth=1.2, alpha=0.8
                )
    left.plot([], [], color=BLUE, linewidth=2, label="ENCORE, one line per subject")
    if conseal_costs is not None:
        left.plot([], [], color=ORANGE, linewidth=2, label="ConSEAL, one line per subject")
    left.set_xlabel("iteration")
    left.set_ylabel("cost, relative to the start")
    left.set_ylim(0, 1.05)
    left.set_title(f"Registering {len(subjects)} subjects onto a template", loc="left")
    left.legend(frameon=False)
    groups = [("before", before, MUTED), ("after ENCORE", after_encore, BLUE)]
    if after_conseal is not None:
        groups.append(("after ConSEAL", after_conseal, ORANGE))
    for position, (_label, values, color) in enumerate(groups):
        jitter = np.random.default_rng(1).uniform(-0.15, 0.15, size=values.size)
        right.scatter(position + jitter, values, s=18, color=color, alpha=0.7)
        right.plot(
            [position - 0.25, position + 0.25], [values.mean()] * 2, color=color, linewidth=3
        )
    right.set_xticks(range(len(groups)))
    right.set_xticklabels([label for label, _, _ in groups])
    right.set_ylabel("correlation between two subjects' connectomes")
    n = len(subjects)
    right.set_title(f"The {n * (n - 1) // 2} pairs of subjects, and the mean", loc="left")
    figure.suptitle(
        f"Aligning {n} {DATASET} subjects: the cost falls for every subject, and the "
        "subjects grow more alike",
        fontsize=14,
        y=1.03,
    )
    save(figure, out, "cohort_alignment.png")


class LazyCohort:
    """SC files loaded when indexed and not kept, so reduce() reads one subject at a time.

    Also records each subject's streamline count as it is read.
    """

    def __init__(self, paths):
        self.paths = list(paths)
        self.count = np.zeros(len(self.paths))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if not -len(self.paths) <= index < len(self.paths):
            raise IndexError(index)
        cc = sbci.load(self.paths[index])
        self.count[index] = float(cc.metadata.get("streamline_count") or 0)
        return cc


# The figures and captions were made with the plain cluster-robust sandwich on G - 1 degrees of
# freedom; local_test's default with groups= is CR2 on Bell-McCaffrey degrees of freedom. VCOV
# keeps the committed figures reproducible: set it to "CR2" to draw them with the default.
VCOV = "CR1"

BAND_MIDPOINTS = {"22-25": 23.5, "26-30": 28.0, "31-35": 33.0, "36+": 37.0}


def open_access_table(path: Path, trait: str) -> dict:
    """Subject id to sex, age band and ``trait``, from an open-access table.

    Either the HCP's own table (ConnectomeDB's open-access csv, with
    ``Subject``, ``Gender``, ``Age`` and ``PMAT24_A_CR``), for which ``trait``
    is a column name such as ``PMAT24_A_CR``, or a table with ``subject``,
    ``sex``, ``age_bin`` and the ``trait`` column.
    """
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if rows and "Subject" in rows[0]:
        column = "PMAT24_A_CR" if trait == "fluid_intelligence_pmat24" else trait
        return {
            f"sub-{r['Subject']}": {"sex": r["Gender"], "age_bin": r["Age"], "trait": r[column]}
            for r in rows
        }
    return {
        r["subject"]: {"sex": r["sex"], "age_bin": r["age_bin"], "trait": r[trait]} for r in rows
    }


def mean_interval(values: np.ndarray, labels: np.ndarray | None) -> float:
    """Half-width of the 95% interval of the mean of ``values``.

    With ``labels`` (the family of each value) the standard error is the
    cluster-robust one, the residuals summed within each family first; without,
    it is the usual one, which is the same with every subject its own family.
    """
    residual = values - values.mean()
    if labels is None:
        return float(1.96 * residual.std(ddof=1) / np.sqrt(values.size))
    _, codes = np.unique(labels, return_inverse=True)
    sums = np.bincount(codes, weights=residual)
    n_groups = sums.size
    return float(1.96 * np.sqrt(n_groups / (n_groups - 1) * (sums**2).sum()) / values.size)


def listed(names: list[str]) -> str:
    """Names in prose: "a", "a and b", "a, b and c"."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def cohort_trait(
    out: Path,
    directory: Path,
    traits: Path,
    trait: str = "fluid_intelligence_pmat24",
    label: str = "fluid intelligence (PMAT24 correct responses)",
    rank: int = 20,
    candidates: int = 1,
    groups: Path | None = None,
    covariates: Path | None = None,
    short: str = "fluid intelligence",
) -> None:
    """FPCA of a full young adult cohort against a trait, given sex, age band and streamline count.

    ``directory`` holds the SC files, ``<subject>_sc.h5``; ``traits`` is an
    open-access table (:func:`open_access_table`) giving each subject's sex,
    age band and ``trait``. Subjects without a value are left out. The fit is
    saved beside the data as ``fpca_rank<rank>_c<candidates>.npz`` and reused on
    the next run, so the figures can be redrawn without refitting.

    ``groups`` is a table with ``subject`` and ``group`` columns, the family of
    each subject. The HCP young adults are twins and siblings, so the tests
    treat families as clusters (``local_test(..., groups=...)``); family
    membership is restricted HCP data, so the table belongs in private storage,
    never in the repository.

    ``covariates``, a table with a ``subject`` column and one numeric column per further
    covariate, adds each to every test, the trait's and sex's, as
    :func:`cohort_coupling` adds them; every subject needs a value. The analysis in the
    documents passes head size (FreeSurfer's estimated intracranial volume, in litres),
    since it differs between the sexes and shapes these measures. ``short`` names the
    trait in titles.
    """
    from sbci.reduction import Reduction

    table = open_access_table(traits, trait)
    built = sorted(p.name.split("_")[0] for p in directory.glob("sub-*_sc.h5"))
    unknown = [s for s in built if s not in table]
    if unknown:
        raise ValueError(f"{len(unknown)} subjects are not in {traits.name}: {unknown[:3]}")
    rows = [dict(subject=s, **table[s]) for s in built]
    keep = [r for r in rows if r["trait"] not in ("", "NA", "nan")]
    if len(keep) != len(rows):
        print(f"  {len(rows) - len(keep)} subjects have no {trait}; left out", flush=True)
    rows = keep
    score = np.array([float(r["trait"]) for r in rows])
    female = np.array([r["sex"] == "F" for r in rows], dtype=float)
    band = np.array([BAND_MIDPOINTS[r["age_bin"]] for r in rows])
    saved = directory.parent / f"fpca_rank{rank}_c{candidates}.npz"
    first = sbci.load(directory / f"{rows[0]['subject']}_sc.h5")
    if saved.exists():
        with np.load(saved) as fit:
            if list(fit["subjects"]) != [r["subject"] for r in rows]:
                raise ValueError(f"{saved.name} was fitted to other subjects; remove it to refit")
            # The package's version does not change with every commit, so a fit cached
            # before the reduction changed (ebdb461 rescored every component) would be
            # reused as it is: say when and by what it was made, and refuse other options.
            made = {k: str(fit[k]) for k in ("sbci_version", "made") if k in fit.files}
            if "rank" in fit.files and (int(fit["rank"]), int(fit["candidates"])) != (
                rank,
                candidates,
            ):
                raise ValueError(f"{saved.name} was fitted with other options; remove it to refit")
            reduction = Reduction(
                basis=fit["basis"],
                scores=fit["scores"],
                scales=fit["scales"],
                explained=fit["explained"],
                objective=np.zeros((rank, 1)),
                mean=fit["mean"] if "mean" in fit.files else None,
            )
            count = fit["count"]
        print(
            f"  reusing {saved.name} (made {made.get('made', 'before the date was kept')}, "
            f"sbci {made.get('sbci_version', '?')}; remove it to refit after the reduction "
            f"changes): {reduction.explained[-1]:.3f} of the norm",
            flush=True,
        )
    else:
        t = time.time()
        cohort = LazyCohort(directory / f"{r['subject']}_sc.h5" for r in rows)
        reduction = sbci.reduce(cohort, rank=rank, candidates=candidates)
        count = cohort.count
        print(
            f"  FPCA rank {rank} (candidates={candidates}) of {len(cohort)} subjects in "
            f"{time.time() - t:.0f}s, loading included: {reduction.explained[-1]:.3f} of the norm",
            flush=True,
        )
        np.savez(
            saved,
            basis=reduction.basis,
            scores=reduction.scores,
            scales=reduction.scales,
            explained=reduction.explained,
            count=count,
            trait=score,
            female=female,
            band=band,
            subjects=np.array([r["subject"] for r in rows]),
            rank=rank,
            candidates=candidates,
            mean=reduction.mean,
            sbci_version=sbci.__version__,
            made=time.strftime("%Y-%m-%d %H:%M"),
        )
    print(
        f"  {len(rows)} subjects, {int(female.sum())} F; "
        f"{trait} {score.min():.0f}-{score.max():.0f}",
        flush=True,
    )
    millions = count / 1e6
    family = None
    if groups is not None:
        with open(groups, newline="") as handle:
            group_of = {r["subject"]: r["group"] for r in csv.DictReader(handle)}
        missing = [r["subject"] for r in rows if r["subject"] not in group_of]
        if missing:
            raise ValueError(
                f"{len(missing)} subjects have no group in {groups.name}: {missing[:3]}"
            )
        family = np.array([group_of[r["subject"]] for r in rows])
        print(f"  {np.unique(family).size} families: the tests treat them as clusters", flush=True)
    extra, columns = [], []
    if covariates is not None:
        with open(covariates, newline="") as handle:
            given = {r.pop("subject"): r for r in csv.DictReader(handle)}
        columns = list(next(iter(given.values())))
        for column in columns:
            value = [given.get(r["subject"], {}).get(column, "") for r in rows]
            value = np.array([float(v) if v not in ("", "NA", "nan") else np.nan for v in value])
            if not np.isfinite(value).all():
                raise ValueError(
                    f"{int((~np.isfinite(value)).sum())} subjects have no {column} in "
                    f"{covariates.name}; the fit holds every subject, so every one needs a value"
                )
            extra.append(value)
            print(
                f"  covariate {column}: median {np.median(value):.4g}; mean "
                f"{value[female == 0].mean():.4g} in men, {value[female == 1].mean():.4g} in "
                f"women; r with {trait} {np.corrcoef(value, score)[0, 1]:+.2f}",
                flush=True,
            )
    given_trait = listed(["sex", "age band", "streamline count", *columns])
    given_sex = listed([short, "age band", "streamline count", *columns])
    design = np.column_stack([score, female, band, millions, *extra])
    sex_design = np.column_stack([female, score, band, millions, *extra])
    result = sbci.local_test(reduction.scores, design, terms=[1], groups=family, vcov=VCOV)
    alone = sbci.local_test(reduction.scores, score, groups=family, vcov=VCOV)
    sexes = sbci.local_test(reduction.scores, sex_design, terms=[1], groups=family, vcov=VCOV)
    if rank > 4:  # what a rank-4 fit, the first four of these components, would say
        rank4 = sbci.local_test(
            reduction.scores[:, :4], design, terms=[1], groups=family, vcov=VCOV
        )
        rank4_sexes = sbci.local_test(
            reduction.scores[:, :4], sex_design, terms=[1], groups=family, vcov=VCOV
        )
        print(
            f"  rank 4 (the first four, {reduction.explained[3]:.3f} of the norm): {trait} "
            f"significant {(rank4.significant() + 1).tolist()}, smallest adjusted p "
            f"{np.nanmin(rank4.adjusted):.2g}; sex significant "
            f"{(rank4_sexes.significant() + 1).tolist()} (components counted from 1)",
            flush=True,
        )
    print(
        f"  sex given the rest, rank {rank}: significant {(sexes.significant() + 1).tolist()}, "
        f"smallest "
        f"adjusted p {np.nanmin(sexes.adjusted):.2g}",
        flush=True,
    )
    found = result.significant()
    correlations = [float(np.corrcoef(reduction.scores[:, k], score)[0, 1]) for k in range(rank)]
    # what the test measures: the trait's partial correlation given the covariates, signed
    partial = np.sign(result.estimate[:, 0]) * np.sqrt(result.partial_r2)
    print(f"  partial r with {trait}: {np.round(partial, 3).tolist()}", flush=True)
    for name, test in (
        (f"{trait} alone", alone),
        (f"{trait} given {given_trait}", result),
    ):
        print(
            f"  {name}: adjusted p {np.round(test.adjusted, 4).tolist()}, "
            f"significant {(test.significant() + 1).tolist()}",
            flush=True,
        )
    for name, v in (
        ("the trait", score),
        ("sex", female),
        ("age band", band),
        ("streamline count", count),
        *zip(columns, extra, strict=True),
    ):
        r = [float(np.corrcoef(reduction.scores[:, k], v)[0, 1]) for k in range(rank)]
        print(f"  r(score, {name}): {np.round(r, 3).tolist()}", flush=True)

    # The two components most associated with the trait. At r near 0.1 a scatter of 943
    # subjects is a cloud, so the trend is drawn as the mean score in each fifth of the
    # trait's range, with its 95% interval (families as clusters, as in the tests), over
    # the subjects themselves. The scatter, the means and the line are unadjusted; the
    # title gives the test's partial r and adjusted p, which are given the covariates.
    # Benjamini-Hochberg ties adjusted p-values; the unadjusted ones order the components
    shown = np.argsort(result.pvalue, kind="stable")[: min(2, rank)]
    edges = np.unique(np.quantile(score, np.linspace(0, 1, 6)))
    groups = np.clip(np.digitize(score, edges[1:-1], right=True), 0, edges.size - 2)
    jitter = np.random.default_rng(0).uniform(-0.3, 0.3, score.size)
    figure, axes = plt.subplots(
        1, len(shown), figsize=(5.8 * len(shown), 4.4), layout="constrained", squeeze=False
    )
    axes = axes[0]
    for axis, k in zip(axes, shown, strict=True):
        scores = reduction.scores[:, k]
        for mask, color, sex in ((female == 1, ORANGE, "women"), (female == 0, BLUE, "men")):
            axis.scatter(
                score[mask] + jitter[mask],
                scores[mask],
                s=7,
                color=color,
                alpha=0.25,
                linewidths=0,
                label=sex,
            )
        bins = [groups == g for g in range(edges.size - 1)]
        centres = [score[b].mean() for b in bins]
        means = [scores[b].mean() for b in bins]
        half = [mean_interval(scores[b], None if family is None else family[b]) for b in bins]
        axis.errorbar(
            centres,
            means,
            yerr=half,
            color=INK,
            marker="o",
            markersize=6,
            linewidth=0,
            elinewidth=2,
            capsize=3,
            label="mean of each fifth, 95% interval",
        )
        slope, intercept = np.polyfit(score, scores, 1)
        grid = np.linspace(score.min(), score.max(), 2)
        axis.plot(grid, slope * grid + intercept, color=INK, linewidth=1.5, linestyle="--")
        low, high = np.percentile(scores, [2, 98])
        axis.set_ylim(low, high)
        axis.set_title(
            f"component {k + 1}: r = {correlations[k]:.2f} as drawn; given the covariates,\n"
            f"partial r = {partial[k]:.2f}, adjusted p = {result.adjusted[k]:.2g}",
            fontsize=12,
        )
        axis.set_xlabel(label)
    axes[0].set_ylabel("score on the component")
    axes[0].legend(frameon=False, markerscale=2, loc="upper left", fontsize=9)
    clusters = "; families as clusters" if family is not None else ""
    figure.suptitle(
        f"FPCA of {len(rows)} HCP Young Adult subjects, rank {rank}: the two components most "
        f"associated with {short},\ngiven {given_trait}{clusters}",
        fontsize=13,
    )
    save(figure, out, "cohort_trait_scores.png")

    def surface(test, name, sign, given):
        """The effect map over a test's significant components, on fsaverage."""
        significant = test.significant()
        effect = test.effect_map(reduction, alpha=0.05)
        effect = effect / np.abs(effect).max()
        figure = first.plot(
            effect,
            views=VIEWS,
            cmap="coolwarm",
            symmetric=True,
            threshold=0.05,
            mesh=DISPLAY_MESH,
            engine=DISPLAY_ENGINE,
        )
        which = (
            f"component {significant[0] + 1}, the one of {rank} significant at FDR 0.05"
            if significant.size == 1
            else f"the {significant.size} components of {rank} significant at FDR 0.05"
        )
        those = "that component" if significant.size == 1 else "those components"
        title = (
            f"The {name} effect carried by {which}, in a rank-{rank} FPCA of {len(rows)} HCP "
            f"Young Adult subjects given {given}{clusters}: the fitted difference, relative to "
            f"its largest value (positive: {sign}); a description of {those}, not a test at "
            "each vertex"
        )
        figure.suptitle(textwrap.fill(title, width=104), fontsize=TITLE_SIZE, y=1.15)
        return figure

    if found.size:
        save(
            surface(result, short, "connectivity higher with higher scores", given_trait),
            out,
            "cohort_trait_effect.png",
        )
    else:
        print("  no component tracks the trait at FDR 0.05; no effect map for it", flush=True)
    # Sex, from the same fit and the same model with the roles swapped: what the
    # analysis finds when the effect is there to be found.
    if sexes.significant().size:
        save(
            surface(sexes, "sex", "connectivity higher in women", given_sex),
            out,
            "cohort_sex_effect.png",
        )


UNIMODAL = (
    "precentral",
    "postcentral",
    "paracentral",
    "pericalcarine",
    "cuneus",
    "lingual",
    "lateraloccipital",
    "transversetemporal",
    "superiortemporal",
)
"""Desikan regions of primary and unimodal sensory and motor cortex."""
TRANSMODAL = (
    "inferiorparietal",
    "supramarginal",
    "precuneus",
    "superiorfrontal",
    "rostralmiddlefrontal",
    "caudalmiddlefrontal",
    "medialorbitofrontal",
    "lateralorbitofrontal",
    "middletemporal",
    "inferiortemporal",
    "posteriorcingulate",
    "isthmuscingulate",
    "rostralanteriorcingulate",
)
"""Desikan regions of association (transmodal) cortex."""


def cohort_coupling(
    out: Path,
    directory: Path,
    fc_directory: Path,
    traits: Path,
    trait: str = "fluid_intelligence_pmat24",
    groups: Path | None = None,
    frames: int = 4800,
    covariates: Path | None = None,
) -> None:
    """Structure-function coupling across a full young adult cohort, and what it tracks.

    For every subject with an SC file in ``directory`` and an FC file of ``frames``
    frames in ``fc_directory`` (all four resting-state runs), the global coupling map;
    the maps are saved beside the FC files as ``coupling_maps.npz`` and reused. Reports
    the mean map's gradient from unimodal to transmodal cortex, how well two halves of
    the cohort (split by family) reproduce it, and, vertex by vertex with the false-
    discovery rate across vertices, the association of coupling with ``trait`` and with
    sex, each given the other, the age band and the streamline count. ``groups`` makes
    families the clusters of every test (:func:`cohort_trait`). ``covariates``, a table
    with a ``subject`` column and one numeric column per further covariate, adds each to
    every test; the analysis in the documents passes head motion (the mean over the four
    runs of the HCP's ``Movement_RelativeRMS_mean.txt``, in mm), since motion shapes FC
    and goes with traits, and head size (FreeSurfer's estimated intracranial volume, in
    litres), since it differs between the sexes. Subjects missing any of them are left
    out. Draws ``cohort_coupling.png``, the mean map, and ``cohort_coupling_sex.png``,
    where coupling differs between women and men.
    """
    from sbci.atlas import load_atlas

    table = open_access_table(traits, trait)
    saved = fc_directory / "coupling_maps.npz"
    if saved.exists():
        with np.load(saved) as z:
            if "frames" in z.files and int(z["frames"]) != frames:
                raise ValueError(
                    f"{saved.name} holds maps of FC with {int(z['frames'])} frames, not {frames}; "
                    "remove it to rebuild"
                )
            names, maps, count = list(z["subjects"]), z["maps"], z["count"]
        print(f"  reusing {saved.name}: {len(names)} subjects", flush=True)
    else:
        t = time.time()
        names, maps, count = [], [], []
        for path in sorted(fc_directory.glob("sub-*_fc.h5")):
            subject = path.name.split("_")[0]
            sc_path = directory / f"{subject}_sc.h5"
            if not sc_path.exists():
                continue
            fc = sbci.load(path)
            if int(fc.metadata.get("fc_frames") or 0) != frames:
                continue
            sc = sbci.load(sc_path)
            names.append(subject)
            maps.append(sc.coupling(fc).astype(np.float32))
            count.append(float(sc.metadata["streamline_count"]))
        maps, count = np.array(maps), np.array(count)
        np.savez(saved, subjects=np.array(names), maps=maps, count=count, frames=frames)
        print(f"  coupling maps of {len(names)} subjects in {time.time() - t:.0f}s", flush=True)
    cortex = ~np.isnan(maps).any(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_map = np.nanmean(maps, axis=0)
    atlas = load_atlas("Desikan")
    labels = np.asarray(atlas.labels)
    region = {
        name[3:] + name[:2]: np.nanmean(mean_map[labels == k + 1])
        for k, name in enumerate(atlas.names)
        if (labels == k + 1).any()
    }
    unimodal = [v for n, v in region.items() if n[:-2] in UNIMODAL]
    transmodal = [v for n, v in region.items() if n[:-2] in TRANSMODAL]
    order = sorted(region.items(), key=lambda kv: kv[1])
    print(
        f"  {len(names)} subjects with all four runs: mean coupling {np.nanmean(mean_map):.3f}; "
        f"unimodal regions {np.mean(unimodal):.3f}, transmodal {np.mean(transmodal):.3f}; lowest "
        + ", ".join(f"{n} {v:.2f}" for n, v in order[:4])
        + "; highest "
        + ", ".join(f"{n} {v:.2f}" for n, v in order[-4:]),
        flush=True,
    )
    rows = [dict(subject=s, **table[s]) for s in names]
    family = np.arange(len(rows)).astype(str)
    if groups is not None:
        with open(groups, newline="") as handle:
            group_of = {r["subject"]: r["group"] for r in csv.DictReader(handle)}
        family = np.array([group_of[s] for s in names])
    halves = np.random.default_rng(0).permutation(np.unique(family))
    first_half = np.isin(family, halves[: halves.size // 2])
    a, b = maps[first_half][:, cortex].mean(axis=0), maps[~first_half][:, cortex].mean(axis=0)
    print(
        f"  two halves of the cohort, split by family ({int(first_half.sum())} and "
        f"{int((~first_half).sum())} subjects): their mean maps correlate at "
        f"r = {np.corrcoef(a, b)[0, 1]:.3f}",
        flush=True,
    )
    known = np.array([r["trait"] not in ("", "NA", "nan") for r in rows])
    score = np.array([float(r["trait"]) if k else np.nan for r, k in zip(rows, known, strict=True)])
    female = np.array([r["sex"] == "F" for r in rows], dtype=float)
    band = np.array([BAND_MIDPOINTS[r["age_bin"]] for r in rows])
    millions = count / 1e6
    extra = []
    if covariates is not None:
        with open(covariates, newline="") as handle:
            given = {r.pop("subject"): r for r in csv.DictReader(handle)}
        columns = list(next(iter(given.values())))
        for column in columns:
            value = [given.get(s, {}).get(column, "") for s in names]
            value = np.array([float(v) if v not in ("", "NA", "nan") else np.nan for v in value])
            known &= np.isfinite(value)
            extra.append(value)
        mean_coupling = maps[:, cortex].mean(axis=1)
        for column, value in zip(columns, extra, strict=True):
            r = [np.corrcoef(value[known], other[known])[0, 1] for other in (score, female)]
            print(
                f"  covariate {column}: median {np.median(value[known]):.4g}; r with {trait} "
                f"{r[0]:+.2f}, with sex (women 1) {r[1]:+.2f}, with mean coupling "
                f"{np.corrcoef(value[known], mean_coupling[known])[0, 1]:+.2f}",
                flush=True,
            )
    clusters = None if groups is None else family[known]
    values = maps[known][:, cortex]
    tests = {}
    for name, design, rises in (
        (trait, np.column_stack([score, female, band, millions, *extra]), "with the score"),
        ("sex", np.column_stack([female, score, band, millions, *extra]), "in women"),
    ):
        design = design[known]
        result = sbci.local_test(values, design, terms=[1], groups=clusters, vcov=VCOV)
        whole = sbci.local_test(values.mean(axis=1), design, terms=[1], groups=clusters, vcov=VCOV)
        tests[name] = result
        hit = result.significant()
        strongest = int(np.nanargmin(result.pvalue))
        r = np.corrcoef(values[:, strongest], design[:, 0])[0, 1]
        direction = "higher" if whole.coefficients[0, 1] > 0 else "lower"
        print(
            f"  coupling against {name}, given the rest ({int(known.sum())} subjects): "
            f"{hit.size} of {values.shape[1]} "
            f"vertices at FDR 0.05 (smallest adjusted p {np.nanmin(result.adjusted):.2g}, "
            f"r {r:+.2f} there); mean coupling p {whole.pvalue[0]:.2g}, {direction} {rises}",
            flush=True,
        )
    first = sbci.load(directory / f"{names[0]}_sc.h5")
    figure = coupling_plot(mean_map, first)
    figure.suptitle(
        f"Structure-function coupling across {len(names)} {DATASET} subjects: at each vertex, "
        "the cosine similarity\nof its SC and FC profiles, averaged over the subjects",
        fontsize=TITLE_SIZE,
        y=1.11,
    )
    save(figure, out, "cohort_coupling.png")

    # Where coupling differs between women and men: the fitted difference at the
    # vertices that survive the correction, and in which regions they lie.
    sexes = tests["sex"]
    hit = sexes.significant()
    if not hit.size:
        return
    difference = np.zeros(maps.shape[1])
    difference[np.flatnonzero(cortex)[hit]] = sexes.coefficients[hit, 1]
    found = difference[np.flatnonzero(cortex)[hit]]
    where = {}
    for vertex in np.flatnonzero(difference):
        k = labels[vertex]
        if k > 0:
            name = atlas.names[k - 1]
            where.setdefault(name, []).append(difference[vertex])
    busiest = sorted(where.items(), key=lambda kv: -len(kv[1]))[:6]
    print(
        f"  sex: coupling higher in women at {100 * (found > 0).mean():.0f}% of the {hit.size} "
        f"vertices, the difference (women minus men) {found.min():+.3f} to {found.max():+.3f}; "
        "most of them in "
        + ", ".join(
            f"{n} ({len(v)}, {'women' if np.mean(v) > 0 else 'men'} higher)" for n, v in busiest
        ),
        flush=True,
    )
    peak = float(np.abs(difference).max())
    figure = first.plot(
        difference,
        views=VIEWS,
        cmap="coolwarm",
        symmetric=True,
        threshold=0.05 * peak,
        mesh=DISPLAY_MESH,
        engine=DISPLAY_ENGINE,
    )
    named = trait.replace("_", " ")
    if trait == "fluid_intelligence_pmat24":
        named = "fluid intelligence"
    nuisance = f"{named}, age band, streamline count" + "".join(
        f", {column}" for column in (columns if covariates is not None else [])
    )
    figure.suptitle(
        f"Where structure-function coupling differs between women and men, {int(known.sum())} "
        f"{DATASET} subjects:\nthe fitted difference (women minus men) at the {hit.size} of "
        f"{values.shape[1]} vertices significant at FDR 0.05,\ngiven {nuisance}"
        + (", families as clusters" if groups is not None else ""),
        fontsize=TITLE_SIZE,
        y=1.15,
    )
    save(figure, out, "cohort_coupling_sex.png")


def coupling_plot(values: np.ndarray, cc):
    """A coupling map on fsaverage, coloured over its own 2nd to 98th percentiles.

    The range is the map's own so that the gradient from sensory to association
    cortex reads, rather than a band of one colour.
    """
    low, high = np.round(np.nanpercentile(values, [2, 98]), 2)
    return cc.plot(
        values,
        views=VIEWS,
        cmap=SURFACE_RAMP,
        symmetric=False,
        vmin=float(low),
        vmax=float(high),
        mesh=DISPLAY_MESH,
        engine=DISPLAY_ENGINE,
    )


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line; a flag it does not know stops it before any work starts.

    Flags are taken whole, never by an abbreviation, as they were read before; and the
    flags of ``--full-cohort`` stop it without that flag, where they were ignored and the
    full set of documentation figures was drawn instead.
    """
    parser = argparse.ArgumentParser(
        prog="hcp_figures.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("cohort", type=Path, help="the cohort directory (manifest.csv, SC, FC)")
    parser.add_argument(
        "out", type=Path, help="where the figures go (given docs/figures, over the committed ones)"
    )
    parser.add_argument("--skip-cohort", action="store_true", help="leave out the cohort figures")
    parser.add_argument("--only-cohort", action="store_true", help="the cohort figures alone")
    parser.add_argument("--no-conseal", action="store_true", help="register with ENCORE alone")
    parser.add_argument(
        "--surfaces-only",
        action="store_true",
        help="the rendered surface figures, no registrations",
    )
    parser.add_argument("--only-recovery", action="store_true", help="the known-warp figures alone")
    parser.add_argument(
        "--only-migration", action="store_true", help="the warp-migration figure alone"
    )
    parser.add_argument(
        "--anatomy", type=Path, help="the first subject's pipeline directory, for the migration"
    )
    parser.add_argument("--device", default=None, help="cpu (the default), or gpu: a CUDA GPU")
    parser.add_argument("--dataset", default=None, help="the cohort's name in the titles")
    full = parser.add_argument_group("a whole cohort against an open-access trait")
    full.add_argument("--full-cohort", type=Path, help="the cohort's SC files")
    full.add_argument("--traits", type=Path, help="the open-access table (needed with it)")
    full.add_argument("--groups", type=Path, help="each subject's family, as clusters")
    full.add_argument("--rank", type=int, help="the functional PCA's rank (20)")
    full.add_argument("--candidates", type=int, help="the fit's starting points (1)")
    full.add_argument("--covariates", type=Path, help="further covariates, such as head size")
    full.add_argument("--full-fc", type=Path, help="the cohort's FC: its coupling instead")
    args = parser.parse_args(argv)
    if args.full_cohort is None:
        named = ("traits", "groups", "rank", "candidates", "covariates", "full_fc")
        given = [f"--{name.replace('_', '-')}" for name in named if getattr(args, name) is not None]
        if given:
            parser.error(f"{', '.join(given)} only go with --full-cohort")
    elif args.traits is None:
        parser.error("--full-cohort needs --traits, a table of open-access measures")
    args.rank = 20 if args.rank is None else args.rank
    args.candidates = 1 if args.candidates is None else args.candidates
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    cohort_dir, out = args.cohort, args.out
    skip_cohort = args.skip_cohort
    only_cohort = args.only_cohort
    no_conseal = args.no_conseal
    surfaces_only = args.surfaces_only  # the rendered surface figures, no registrations
    only_recovery = args.only_recovery  # the known-warp figures alone
    only_migration = args.only_migration  # the warp-migration figure alone
    # --full-cohort DIR --traits CSV: the full cohort's SC files and an open-access table;
    # draws the FPCA-against-a-trait figures from them and nothing else.
    if args.full_cohort is not None:
        directory = args.full_cohort
        traits = args.traits
        groups = args.groups
        rank = args.rank
        candidates = args.candidates
        # --covariates CSV: further covariates for every test, such as head size
        extra = args.covariates
        out.mkdir(parents=True, exist_ok=True)
        if args.full_fc is not None:
            # --full-fc DIR: the cohort's FC files; the coupling analysis instead of the FPCA
            fc_directory = args.full_fc
            print("full cohort coupling", flush=True)
            cohort_coupling(out, directory, fc_directory, traits, groups=groups, covariates=extra)
            return 0
        print("full cohort", flush=True)
        cohort_trait(
            out,
            directory,
            traits,
            rank=rank,
            candidates=candidates,
            groups=groups,
            covariates=extra,
        )
        return 0
    # --anatomy DIR: the first subject's pipeline directory (its FreeSurfer ?h.sulc and
    # registered spheres), for the warp-migration figure; skipped without it.
    anatomy = args.anatomy
    device = "cpu"
    if args.device is not None:
        device = args.device
        from sbci import _device

        try:  # before the cohort is loaded, not after the single-subject figures
            _device.check(device)
        except (ValueError, ImportError, RuntimeError) as exc:
            print(f"--device {device}: {exc}", file=sys.stderr)
            return 2
    global DATASET
    if args.dataset is not None:
        DATASET = args.dataset
    out.mkdir(parents=True, exist_ok=True)
    subjects, functional = load_cohort(cohort_dir)
    print(f"loaded {len(subjects)} {DATASET} subjects", flush=True)
    first = subjects[0]
    if surfaces_only:
        print("surface figures", flush=True)
        seed_profile(out, first)
        if any(functional):
            coupling(out, subjects, functional)
        smoothing_power(out, first, subjects[1:])
        return 0
    if only_migration and anatomy is None:
        print("--only-migration needs --anatomy, the subject's pipeline directory", file=sys.stderr)
        return 2
    if only_recovery or only_migration:
        experiment = known_warp_experiment(first)
        if only_recovery:
            print("alignment recovery", flush=True)
            alignment_recovery(out, first, experiment)
        if anatomy is not None:
            print("warp migration", flush=True)
            migration_power(out, first, experiment, anatomy)
        return 0
    if not only_cohort:
        print("single subject", flush=True)
        seed_profile(out, first)
        region_matrix(
            out,
            first,
            title=f"An {DATASET} subject parcellated with the Desikan atlas (68 regions)",
        )
        print("kernel", flush=True)
        spherical_kernel(out)
        if any(functional):
            coupling(out, subjects, functional)
        print("smoothing", flush=True)
        smoothing_power(out, first, subjects[1:])
        print("alignment recovery", flush=True)
        experiment = known_warp_experiment(first)
        alignment_recovery(out, first, experiment)
        if anatomy is not None:
            print("warp migration", flush=True)
            migration_power(out, first, experiment, anatomy)
    if not skip_cohort:
        print("cohort", flush=True)
        cohort_figures(out, subjects, conseal=not no_conseal, device=device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
