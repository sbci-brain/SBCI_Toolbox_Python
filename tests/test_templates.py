"""Carrying a warp to another template's sphere: the maps invert, and a warp survives the trip."""

import numpy as np
import pytest

import sbci
from sbci.alignment import Warp, bundled_grid_digest, normalize_rows
from sbci.templates import (
    SphereMap,
    TemplateWarp,
    chain_to,
    fsaverage_to_fslr,
    grid_to_fsaverage,
    migrate_warp,
    template_mesh,
)

HALF = 2562

#: How closely the maps carry points, with the weights of the ray through each point. A map and
#: its inverse undo each other to rounding wherever the way back finds a point in the triangle
#: it went through. A point close enough to an edge, where two faces lie about as near, can be
#: found in the neighbouring triangle instead, and misses by up to a few millionths of a
#: degree: on a million random points, 7 to 79 did through a single map, by up to 2.3e-6
#: degrees, and 78 through the chain to fs_LR and back, by up to 1.9e-6. Rounding decides some
#: of those, so the migrated figures move with it: each figure below is the largest seen with
#: every lookup rounded otherwise, as another LAPACK would round it, and on OpenBLAS. Each
#: bound is ten times that figure, rounded up to 1, 2 or 5 times a power of ten. The
#: closest-point weights used before missed every point, by up to 0.0024 degrees on a round
#: trip, 0.0057 on the identity and 0.0063 in its Jacobian.
ROUNDING_DEGREES = 5e-13  # a point found in the same triangle both ways, a vertex: 2.6e-14
ROUND_TRIP_DEGREES = 5e-5  # any point through a map or the chain and back: 2.3e-6
IDENTITY_DEGREES = 2e-8  # the identity warp, fresh or reloaded, migrated to fs_LR: 1.7e-9
ROTATION_DEGREES = 1e-8  # a 3-degree rotation migrated, against its conjugate: 7.4e-10
JACOBIAN = 1e-8  # the migrated Jacobians, against the exact area ratio: 5.4e-10


def _random_points(n: int, seed: int) -> np.ndarray:
    return normalize_rows(np.random.default_rng(seed).standard_normal((n, 3)))


def _degrees(p, q) -> np.ndarray:
    """The angle between unit vectors, from their chord: exact to rounding at any size.

    ``arccos`` of the dot product cannot resolve less than about 1e-6 degrees.
    """
    chord = np.linalg.norm(normalize_rows(p) - normalize_rows(q), axis=1)
    return np.degrees(2 * np.arcsin(np.clip(chord / 2, 0.0, 1.0)))


def _assert_round_trip(points, back):
    """Every point back within ROUND_TRIP_DEGREES, and all but a few to rounding."""
    error = _degrees(points, back)
    assert error.max() < ROUND_TRIP_DEGREES
    assert np.mean(error < ROUNDING_DEGREES) > 0.99


def _bundled(lh_vertices, lh_jacobian, rh_vertices, rh_jacobian, **frame) -> Warp:
    """A warp of the bundled sphere built here, named as such so migrate_warp does not warn."""
    return Warp(
        lh_vertices,
        lh_jacobian,
        rh_vertices,
        rh_jacobian,
        grid_digest=bundled_grid_digest(),
        **frame,
    )


def test_grid_to_fsaverage_inverts_and_is_exact_at_vertices():
    left, _ = grid_to_fsaverage()
    assert left.source.shape == (HALF, 3)
    assert _degrees(left.forward(left.source), left.target).max() < ROUNDING_DEGREES
    points = _random_points(2000, 0)
    _assert_round_trip(points, left.inverse(left.forward(points)))


def test_fsaverage_to_fslr_inverts():
    left, right = fsaverage_to_fslr()
    assert left.source.shape == (32492, 3) and right.faces.shape == (64980, 3)
    points = _random_points(2000, 1)
    for step in (left, right):
        _assert_round_trip(points, step.inverse(step.forward(points)))


def test_the_whole_chain_to_fslr_inverts():
    left, _ = chain_to("fs_LR_32k")
    points = _random_points(2000, 2)
    _assert_round_trip(points, left.inverse(left.forward(points)))


def test_an_identity_warp_migrates_to_the_identity():
    sphere = sbci.load_surface("sphere")
    vertices = np.asarray(sphere.vertices, dtype=np.float64)
    warp = _bundled(
        lh_vertices=normalize_rows(vertices[:HALF]),
        lh_jacobian=np.ones(HALF),
        rh_vertices=normalize_rows(vertices[HALF:]),
        rh_jacobian=np.ones(HALF),
    )
    moved = migrate_warp(warp, to="fs_LR_32k")
    (left_vertices, _), (right_vertices, _) = template_mesh("fs_LR_32k")
    assert _degrees(moved.lh_vertices, left_vertices).max() < IDENTITY_DEGREES
    assert _degrees(moved.rh_vertices, right_vertices).max() < IDENTITY_DEGREES
    assert abs(moved.lh_jacobian - 1).max() < JACOBIAN
    assert abs(moved.rh_jacobian - 1).max() < JACOBIAN


def test_a_migrated_warp_carries_its_jacobian_to_the_template():
    """A warp that draws the sphere toward a point shrinks the area there, on fs_LR too.

    Only an identity's Jacobian was checked, to be near 1: inverted, or replaced by ones,
    it passed. The migrated one follows the grid's area ratio carried to fs_LR (r = 0.87;
    inverted, -0.85).
    """
    from sbci.alignment import MeshQuery, voronoi_areas

    sphere = sbci.load_surface("sphere")
    left = sphere.hemisphere("L")
    base = normalize_rows(np.asarray(left.vertices, dtype=np.float64))
    centre = normalize_rows(np.array([[0.3, -0.5, 0.8]]))[0]
    images = normalize_rows(base + 0.25 * (centre - (base @ centre)[:, None] * base))
    ratio = voronoi_areas(images, left.faces) / voronoi_areas(base, left.faces)
    assert ratio.min() < 0.8 and ratio.max() > 1.2  # it shrinks and it stretches
    whole = normalize_rows(np.asarray(sphere.vertices, dtype=np.float64))
    moved = migrate_warp(_bundled(images, ratio, whole[HALF:], np.ones(HALF)), to="fs_LR_32k")
    (target, _), _ = template_mesh("fs_LR_32k")
    chain, _ = chain_to("fs_LR_32k")
    weights, indices = MeshQuery(base, left.faces).query(chain.inverse(target))
    expected = (weights * ratio[indices]).sum(axis=1)
    assert np.corrcoef(moved.lh_jacobian, expected)[0, 1] > 0.75


def test_a_rotation_migrates_to_its_conjugate():
    """A rotation of the grid's sphere must, on fs_LR, agree with rotating through the maps."""
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_rotvec(np.radians(3.0) * np.array([0.0, 0.0, 1.0])).as_matrix()
    sphere = sbci.load_surface("sphere")
    vertices = normalize_rows(np.asarray(sphere.vertices, dtype=np.float64))
    warp = _bundled(
        lh_vertices=vertices[:HALF] @ rotation.T,
        lh_jacobian=np.ones(HALF),
        rh_vertices=vertices[HALF:] @ rotation.T,
        rh_jacobian=np.ones(HALF),
    )
    moved = migrate_warp(warp, to="fs_LR_32k")
    chain, _ = chain_to("fs_LR_32k")
    (target, faces), _ = template_mesh("fs_LR_32k")
    expected = chain.forward(chain.inverse(target) @ rotation.T)
    assert _degrees(moved.lh_vertices, expected).max() < ROTATION_DEGREES
    assert np.median(_degrees(moved.lh_vertices, target)) > 1.0  # it did move
    # a rotation keeps areas, so its Jacobian on fs_LR is the conjugate's own area ratio
    from sbci.alignment import voronoi_areas

    ratio = voronoi_areas(expected, faces) / voronoi_areas(target, faces)
    assert abs(moved.lh_jacobian - ratio).max() < JACOBIAN


def test_migrated_warp_round_trips_and_saves(tmp_path):
    sphere = sbci.load_surface("sphere")
    vertices = normalize_rows(np.asarray(sphere.vertices, dtype=np.float64))
    warp = _bundled(
        lh_vertices=vertices[:HALF],
        lh_jacobian=np.ones(HALF),
        rh_vertices=vertices[HALF:],
        rh_jacobian=np.ones(HALF),
    )
    moved = migrate_warp(warp, to="fs_LR_32k")
    again = TemplateWarp.load(moved.save(tmp_path / "warp.npz"))
    np.testing.assert_allclose(again.lh_vertices, moved.lh_vertices)
    assert again.template == "fs_LR_32k"
    points = _random_points(50, 3)
    assert moved.apply(points, "L").shape == (50, 3)
    nib = pytest.importorskip("nibabel")
    left, right = moved.to_gifti(tmp_path / "sub-example")
    image = nib.load(str(left))
    assert image.darrays[0].data.shape == (32492, 3)
    assert abs(np.linalg.norm(image.darrays[0].data, axis=1) - 100).max() < 1e-2


def test_a_reloaded_warp_migrates_with_its_own_rotations(tmp_path):
    """A warp saved and loaded carries ENCORE's grid rotations, so migrating it needs no argument.

    Before the second review's finding C the rotations lived only in
    ``Alignment.grid_rotations``: a warp read back from its file was taken as
    unrotated, and the identity warp of the rotated grid landed 15 degrees
    from where it belongs on fs_LR.
    """
    from sbci.alignment import pole_rotation

    sphere = sbci.load_surface("sphere")
    vertices = normalize_rows(np.asarray(sphere.vertices, dtype=np.float64))
    lh_rotation, rh_rotation = pole_rotation(vertices[:HALF]), pole_rotation(vertices[HALF:])
    assert not np.allclose(lh_rotation, np.eye(3))
    # the identity warp of the rotated grids, as align() returns it
    warp = _bundled(
        lh_vertices=vertices[:HALF] @ lh_rotation.T,
        lh_jacobian=np.ones(HALF),
        rh_vertices=vertices[HALF:] @ rh_rotation.T,
        rh_jacobian=np.ones(HALF),
        lh_rotation=lh_rotation,
        rh_rotation=rh_rotation,
    )
    reloaded = Warp.load(warp.save(tmp_path / "sub-rotated_warp.npz"))
    np.testing.assert_array_equal(reloaded.lh_rotation, lh_rotation)

    own = migrate_warp(reloaded, to="fs_LR_32k")
    explicit = migrate_warp(reloaded, to="fs_LR_32k", grid_rotations=(lh_rotation, rh_rotation))
    np.testing.assert_array_equal(own.lh_vertices, explicit.lh_vertices)
    np.testing.assert_array_equal(own.rh_vertices, explicit.rh_vertices)
    (left_vertices, _), _ = template_mesh("fs_LR_32k")
    # an identity lands on the template
    assert _degrees(own.lh_vertices, left_vertices).max() < IDENTITY_DEGREES
    # an explicit argument still overrides: read as unrotated, the same file is a 15-degree rotation
    unrotated = migrate_warp(reloaded, to="fs_LR_32k", grid_rotations=(np.eye(3), np.eye(3)))
    assert np.median(_degrees(unrotated.lh_vertices, left_vertices)) > 5.0


def test_apply_refuses_a_hemisphere_other_than_l_or_r():
    points = np.eye(3)
    warp = TemplateWarp("fs_LR_32k", points, np.ones(3), points, np.ones(3), faces=(None, None))
    for hemisphere in ("left", "l", "X", ""):
        with pytest.raises(ValueError, match="'L' or 'R'"):
            warp.apply(points, hemisphere)


def test_save_returns_the_file_numpy_wrote(tmp_path):
    """``np.savez_compressed`` adds ``.npz`` to a name without it; the returned path must exist."""
    (left, left_faces), (right, right_faces) = template_mesh("fs_LR_32k")
    warp = TemplateWarp(
        "fs_LR_32k",
        left,
        np.ones(left.shape[0]),
        right,
        np.ones(right.shape[0]),
        faces=(left_faces, right_faces),
    )
    path = warp.save(tmp_path / "sub-example_warp")
    assert path == tmp_path / "sub-example_warp.npz" and path.exists()
    assert TemplateWarp.load(path).template == "fs_LR_32k"
    assert warp.save(tmp_path / "sub-example_warp.npz") == tmp_path / "sub-example_warp.npz"


def test_maps_need_one_vertex_set():
    with pytest.raises(ValueError, match="same"):
        SphereMap(np.eye(3), np.eye(4)[:, :3][:2], np.array([[0, 1, 2]]))


# --- reading spheres from GIFTI ----------------------------------------------


def _tetrahedron():
    """The smallest closed triangle mesh: four unit vertices, four faces."""
    vertices = normalize_rows(
        np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    )
    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    return vertices, faces


def _rotated(vertices, degrees):
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_rotvec(np.radians(degrees) * np.array([0.0, 0.0, 1.0])).as_matrix()
    return vertices @ rotation.T


def _write_sphere(path, vertices, faces, triangles_first=False, intents=True):
    """A GIFTI sphere at radius 100, its two arrays in either order, with or without intents."""
    nib = pytest.importorskip("nibabel")
    from nibabel import gifti

    coordinates = gifti.GiftiDataArray(
        (vertices * 100.0).astype(np.float32),
        intent="NIFTI_INTENT_POINTSET" if intents else 0,
        datatype="NIFTI_TYPE_FLOAT32",
    )
    triangles = gifti.GiftiDataArray(
        faces.astype(np.int32),
        intent="NIFTI_INTENT_TRIANGLE" if intents else 0,
        datatype="NIFTI_TYPE_INT32",
    )
    arrays = [triangles, coordinates] if triangles_first else [coordinates, triangles]
    nib.save(gifti.GiftiImage(darrays=arrays), str(path))
    return path


@pytest.mark.parametrize("triangles_first", [False, True])
def test_from_gifti_finds_the_arrays_by_intent_not_position(tmp_path, triangles_first):
    """A GIFTI may store its triangles first; a source vertex still lands on its rotated image."""
    vertices, faces = _tetrahedron()
    rotated = _rotated(vertices, 25.0)
    source = _write_sphere(tmp_path / "source.surf.gii", vertices, faces, triangles_first)
    # the target in the other order: the two files need not even agree
    target = _write_sphere(tmp_path / "target.surf.gii", rotated, faces, not triangles_first)

    sphere_map = SphereMap.from_gifti(source, target)
    np.testing.assert_array_equal(sphere_map.faces, faces)
    np.testing.assert_allclose(sphere_map.forward(vertices), rotated, atol=1e-6)
    np.testing.assert_allclose(sphere_map.inverse(rotated), vertices, atol=1e-6)


def test_from_gifti_assumes_the_conventional_order_only_without_intents(tmp_path):
    vertices, faces = _tetrahedron()
    rotated = _rotated(vertices, 40.0)
    source = _write_sphere(tmp_path / "source.surf.gii", vertices, faces, intents=False)
    target = _write_sphere(tmp_path / "target.surf.gii", rotated, faces, intents=False)
    sphere_map = SphereMap.from_gifti(source, target)
    np.testing.assert_allclose(sphere_map.forward(vertices), rotated, atol=1e-6)
    # triangles first and no intents: the dtypes give it away, and it is refused rather than guessed
    reversed_ = _write_sphere(tmp_path / "rev.surf.gii", vertices, faces, True, intents=False)
    with pytest.raises(ValueError, match="one coordinate array and one triangle array"):
        SphereMap.from_gifti(reversed_, target)


def test_from_gifti_refuses_a_file_without_one_of_each_array(tmp_path):
    nib = pytest.importorskip("nibabel")
    from nibabel import gifti

    vertices, faces = _tetrahedron()
    coordinates = gifti.GiftiDataArray(
        (vertices * 100.0).astype(np.float32),
        intent="NIFTI_INTENT_POINTSET",
        datatype="NIFTI_TYPE_FLOAT32",
    )
    nib.save(gifti.GiftiImage(darrays=[coordinates, coordinates]), str(tmp_path / "twice.surf.gii"))
    good = _write_sphere(tmp_path / "good.surf.gii", vertices, faces)
    with pytest.raises(ValueError, match="found 2 and 0 by intent"):
        SphereMap.from_gifti(tmp_path / "twice.surf.gii", good)


def test_from_gifti_refuses_two_different_meshes(tmp_path):
    vertices, faces = _tetrahedron()
    source = _write_sphere(tmp_path / "source.surf.gii", vertices, faces)
    target = _write_sphere(
        tmp_path / "target.surf.gii", vertices, faces[::-1], triangles_first=True
    )
    with pytest.raises(ValueError, match="do not share a face list"):
        SphereMap.from_gifti(source, target)


@pytest.mark.parametrize("count", [642, 4000])
def test_a_warp_of_another_size_is_refused(count):
    """4000 images a hemisphere migrated with errors of 180 degrees; 642 met an IndexError."""
    images = _random_points(count, 4)
    warp = Warp(images, np.ones(count), images, np.ones(count))
    with pytest.raises(ValueError, match=rf"\({count}, 3\).*\(2562, 3\)"):
        migrate_warp(warp, to="fs_LR_32k")


def test_a_warp_of_another_grid_of_as_many_vertices_is_refused():
    """An icosphere's 2562 vertices a hemisphere, elsewhere on the sphere, migrated silently.

    The warp's grid digest says which grid it was estimated on; the bundled sphere's own
    warps carry the bundled digest and migrate as before.
    """
    from types import SimpleNamespace

    from sbci.alignment import bundled_grid_digest, grid_digest
    from sbci.conseal import icosphere

    vertices, faces = icosphere(4)
    assert vertices.shape == (HALF, 3)
    other = SimpleNamespace(vertices=vertices, faces=faces)
    identity = Warp(vertices, np.ones(HALF), vertices, np.ones(HALF))
    identity.grid_digest = grid_digest(other, other)
    with pytest.raises(ValueError, match="another grid than the bundled ico4 sphere"):
        migrate_warp(identity, to="fs_LR_32k")

    sphere = sbci.load_surface("sphere")
    bundled = normalize_rows(np.asarray(sphere.vertices, dtype=np.float64))
    warp = Warp(bundled[:HALF], np.ones(HALF), bundled[HALF:], np.ones(HALF))
    warp.grid_digest = bundled_grid_digest()
    with pytest.warns(UserWarning, match="no grid_digest"):
        unnamed = migrate_warp(Warp(bundled[:HALF], np.ones(HALF), bundled[HALF:], np.ones(HALF)))
    np.testing.assert_array_equal(migrate_warp(warp).lh_vertices, unnamed.lh_vertices)


def test_a_warp_file_written_before_the_digest_migrates_on_its_size(tmp_path):
    """A file without ``grid_digest`` loads with ``None``; its size is checked, and it warns."""
    sphere = sbci.load_surface("sphere")
    vertices = normalize_rows(np.asarray(sphere.vertices, dtype=np.float64))
    path = tmp_path / "sub-older_warp.npz"
    ones = np.ones(HALF)
    np.savez_compressed(
        path,
        lh_vertices=vertices[:HALF],
        lh_jacobian=ones,
        rh_vertices=vertices[HALF:],
        rh_jacobian=ones,
        lh_rotation=np.eye(3),
        rh_rotation=np.eye(3),
    )
    older = Warp.load(path)
    assert older.grid_digest is None
    with pytest.warns(UserWarning, match="no grid_digest"):
        moved = migrate_warp(older, to="fs_LR_32k")
    (left_vertices, _), _ = template_mesh("fs_LR_32k")
    assert _degrees(moved.lh_vertices, left_vertices).max() < IDENTITY_DEGREES


def test_the_deformed_spheres_name_their_hemisphere_and_space_as_hcps_do(tmp_path):
    """HCP's spheres carry AnatomicalStructurePrimary, GeometricType and Talairach coordinates.

    Connectome Workbench reads the hemisphere from the first; the files carried none of it.
    """
    nib = pytest.importorskip("nibabel")
    (left, left_faces), (right, right_faces) = template_mesh("fs_LR_32k")
    warp = TemplateWarp(
        "fs_LR_32k",
        left,
        np.ones(len(left)),
        right,
        np.ones(len(right)),
        faces=(left_faces, right_faces),
    )
    written = warp.to_gifti(tmp_path / "sub-example")
    for path, structure in zip(written, ("CortexLeft", "CortexRight"), strict=True):
        (points,) = [a for a in nib.load(str(path)).darrays if a.intent == 1008]
        assert points.meta["AnatomicalStructurePrimary"] == structure
        assert points.meta["GeometricType"] == "Spherical"
        talairach = nib.nifti1.xform_codes.code["NIFTI_XFORM_TALAIRACH"]
        assert points.coordsys.dataspace == points.coordsys.xformspace == talairach
        np.testing.assert_array_equal(points.coordsys.xform, np.eye(4))


def test_each_grid_vertex_is_the_fsaverage_vertex_of_its_own_number():
    """Grid vertex i of a hemisphere is fsaverage's vertex i, as the pipeline's mapping lists it.

    The bundled file matched them on the inflated surfaces until October 2026,
    nearest to nearest, and took a neighbouring fsaverage vertex for 27 of
    them (14 left, 13 right) -- half a degree off on the standard sphere,
    which migrate_warp carried into every migrated warp there.
    """
    from importlib import resources

    with np.load(resources.files("sbci.data.surfaces") / "fsaverage_sphere_ico4.npz") as data:
        index = np.asarray(data["fsaverage_index"])
        vertices = np.asarray(data["vertices"])
    np.testing.assert_array_equal(index, np.tile(np.arange(2562), 2))
    np.testing.assert_allclose(np.linalg.norm(vertices, axis=1), 1.0, atol=1e-12)


def test_a_warp_without_a_digest_is_migrated_with_a_warning():
    """Nothing tells which frame such a warp is in, so migrate_warp says so.

    One of align's grid, turned 17 degrees off the poles, given without its turn lands a
    median 15 degrees from where it belongs (14.8), as the warning says; it was migrated
    silently.
    """
    import warnings

    from sbci.alignment import pole_rotation

    sphere = sbci.load_surface("sphere")
    vertices = normalize_rows(np.asarray(sphere.vertices, dtype=np.float64))
    turns = pole_rotation(vertices[:HALF]), pole_rotation(vertices[HALF:])
    turned = Warp(  # align's identity warp, its rotations left out
        vertices[:HALF] @ turns[0].T, np.ones(HALF), vertices[HALF:] @ turns[1].T, np.ones(HALF)
    )
    with pytest.warns(UserWarning, match="some 15 degrees off on median") as caught:
        moved = migrate_warp(turned, to="fs_LR_32k")
    assert len(caught) == 1 and "bundled_grid_digest" in str(caught[0].message)
    (left_vertices, _), (right_vertices, _) = template_mesh("fs_LR_32k")
    off = np.r_[
        _degrees(moved.lh_vertices, left_vertices), _degrees(moved.rh_vertices, right_vertices)
    ]
    assert abs(np.median(off) - 15) < 1  # as far off as it says
    # with its rotations and a digest it lands on the template, and nothing is said
    named = _bundled(
        turned.lh_vertices,
        turned.lh_jacobian,
        turned.rh_vertices,
        turned.rh_jacobian,
        lh_rotation=turns[0],
        rh_rotation=turns[1],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        placed = migrate_warp(named, to="fs_LR_32k")
    assert _degrees(placed.lh_vertices, left_vertices).max() < IDENTITY_DEGREES


def test_the_template_spheres_are_on_the_unit_sphere():
    """fs_LR's spheres are stored in float32, up to 4e-8 off the unit sphere; they come back."""
    for vertices, _ in template_mesh("fs_LR_32k"):
        assert abs(np.linalg.norm(vertices, axis=1) - 1).max() < 1e-15


def test_a_map_carries_a_point_with_the_weights_of_the_ray_through_it():
    """The point the ray meets on the flat face, not the face's closest point to it.

    On the coarsest mesh, a tetrahedron, the two differ by the face's sag: a map that rotates
    the sphere carries a point to its rotation only with the ray's weights.
    """
    from scipy.spatial.transform import Rotation

    vertices, faces = _tetrahedron()
    turn = Rotation.from_rotvec(np.radians(30.0) * normalize_rows([[1.0, 2.0, 0.5]])[0])
    sphere_map = SphereMap(vertices, vertices @ turn.as_matrix().T, faces)
    points = _random_points(500, 7)
    expected = points @ turn.as_matrix().T
    # measured 3.3e-14 and 4.3e-14 degrees; closest-point weights missed by up to 27
    assert _degrees(sphere_map.forward(points), expected).max() < 5e-13
    assert _degrees(sphere_map.inverse(expected), points).max() < 5e-13
