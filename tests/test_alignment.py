"""ENCORE alignment: the properties that hold without a MATLAB reference.

The numerical comparison against a real MATLAB run lives in
``test_matlab_reference.py`` and skips without it. What is asserted here is
what the mathematics guarantees on any mesh: areas that sum to the surface, a
basis orthonormal in the area inner product, an identity warp with unit
Jacobian, a template that is a unit vector, and a registration that does not
increase its own cost.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from sbci.alignment import (
    AXIS_CLEARANCE,
    TEMPLATE_TOLERANCE,
    Alignment,
    Concon,
    Encore,
    MeshQuery,
    SphericalGrid,
    SphericalWarp,
    Warp,
    _harmonic_derivatives,
    _legendre_derivatives,
    align,
    cart_to_sphere,
    gradient_operators,
    normalize_rows,
    pole_rotation,
    rotate_off_poles,
    sphere_exp_map,
    sphere_log_map,
    tangent_basis,
    triangles_fold,
    voronoi_areas,
)


def icosphere(subdivisions=1):
    """A subdivided icosahedron, as the reference's ``icosphere``."""
    t = (1 + np.sqrt(5)) / 2
    vertices = [
        [-1, t, 0],
        [1, t, 0],
        [-1, -t, 0],
        [1, -t, 0],
        [0, -1, t],
        [0, 1, t],
        [0, -1, -t],
        [0, 1, -t],
        [t, 0, -1],
        [t, 0, 1],
        [-t, 0, -1],
        [-t, 0, 1],
    ]
    vertices = [np.array(v, dtype=float) for v in vertices]
    faces = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ]

    for _ in range(subdivisions):
        midpoints = {}
        refined = []
        for corner_a, corner_b, corner_c in faces:
            middles = []
            for i, j in ((corner_a, corner_b), (corner_b, corner_c), (corner_c, corner_a)):
                key = (min(i, j), max(i, j))
                if key not in midpoints:
                    midpoints[key] = len(vertices)
                    vertices.append((vertices[i] + vertices[j]) / 2)
                middles.append(midpoints[key])
            ab, bc, ca = middles
            refined += [[corner_a, ab, ca], [corner_b, bc, ab], [corner_c, ca, bc], [ab, bc, ca]]
        faces = refined

    points = np.array(vertices)
    return points / np.linalg.norm(points, axis=1, keepdims=True), np.array(faces)


@pytest.fixture(scope="module")
def sphere():
    """A coarse sphere, rotated so no vertex sits on the coordinate axis."""
    vertices, faces = icosphere(1)
    return rotate_off_poles(vertices), faces


@pytest.fixture(scope="module")
def grid(sphere):
    return SphericalGrid(sphere[0], sphere[1], order=2)


@pytest.fixture(scope="module")
def ico4_grids():
    """The bundled sphere's two hemispheres, rotated off the poles, at a low basis order."""
    from sbci.alignment import _hemisphere_grids

    return _hemisphere_grids(order=2)


def test_voronoi_areas_cover_the_surface(sphere):
    """Every triangle's area is distributed, so the total is the mesh area."""
    vertices, faces = sphere
    corners = vertices[faces]
    mesh_area = (
        0.5
        * np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
        ).sum()
    )
    assert voronoi_areas(vertices, faces).sum() == pytest.approx(mesh_area, rel=1e-12)


def test_voronoi_areas_are_positive(sphere):
    assert voronoi_areas(*sphere).min() > 0


def test_exp_and_log_are_inverse(grid):
    gamma = 0.3 * (grid.e1 * np.sin(grid.theta)[:, None] + grid.e2 * np.cos(grid.phi)[:, None])
    moved = sphere_exp_map(grid.vertices, gamma)
    np.testing.assert_allclose(np.linalg.norm(moved, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(sphere_log_map(grid.vertices, moved), gamma, atol=1e-10)


def test_the_basis_is_orthonormal_in_the_area_inner_product(grid):
    """Each field is normalized against the Voronoi areas, as the reference does."""
    norms = ((grid.basis[:, :, 0] ** 2 + grid.basis[:, :, 1] ** 2) * grid.areas[:, None]).sum(
        axis=0
    )
    np.testing.assert_allclose(norms, 1.0, atol=1e-10)


def test_the_basis_has_the_size_the_order_implies(sphere):
    for order in (2, 3, 4):
        basis, laplacian = tangent_basis(order, *cart_to_sphere(sphere[0]), voronoi_areas(*sphere))
        assert basis.shape == (sphere[0].shape[0], 2 * (order + 1) ** 2 - 2, 2)
        assert laplacian.shape == basis.shape[:2]
        # The rotated half is divergence free, so it carries no Laplacian.
        assert np.abs(laplacian[:, basis.shape[1] // 2 :]).max() == 0.0


def test_a_query_at_a_vertex_returns_that_vertex(grid):
    weights, indices = MeshQuery(grid.vertices, grid.faces).query(grid.vertices)
    recovered = (weights[:, :, None] * grid.vertices[indices]).sum(axis=1)
    np.testing.assert_allclose(recovered, grid.vertices, atol=1e-12)


def test_the_point_search_gives_the_same_bits_in_any_number_of_threads(grid):
    # Ten blocks of points on the sphere, outside it and near its centre, so that the
    # candidates' search, the search near a point and the search of every face all run
    # in the threads; each block searched alone, one thread, is what the loop did.
    rng = np.random.default_rng(3)
    points = rng.standard_normal((5000, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    points[::7] *= 1.3
    points[::11] *= 0.2
    query = MeshQuery(grid.vertices, grid.faces, block=512)
    alone = [query.query_faces(points[s : s + 512], threads=1) for s in range(0, 5000, 512)]
    expected = tuple(np.concatenate([part[k] for part in alone]) for k in range(3))
    for threads in (1, 2, 3, 8, None):
        found = query.query_faces(points, threads=threads)
        assert all(np.array_equal(f, e) for f, e in zip(found, expected, strict=True))


def test_barycentric_weights_sum_to_one(grid):
    rng = np.random.default_rng(0)
    points = grid.vertices + 0.02 * rng.standard_normal(grid.vertices.shape)
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    weights, _ = MeshQuery(grid.vertices, grid.faces).query(points)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-12)


def test_the_identity_warp_has_unit_jacobian(grid):
    warp = SphericalWarp(grid, delta=1e-5)
    np.testing.assert_array_equal(warp.vertices, grid.vertices)
    np.testing.assert_allclose(warp.jacobian, 1.0, atol=1e-12)


def test_composing_a_zero_displacement_moves_no_vertex(grid):
    warp = SphericalWarp(grid, delta=1e-5)
    composed = warp.compose(np.zeros((grid.n_vertices, 2)))
    np.testing.assert_allclose(composed.vertices, grid.vertices, atol=1e-12)


def _uncalibrated(warp):
    """``warp`` with its Jacobian as the reference forms it, without the calibration."""
    clone = copy.copy(warp)
    clone.jacobian = warp._raw_jacobian()
    return clone


def test_a_zero_step_keeps_the_identity_jacobian_at_one(grid, ico4_grids):
    """The scheme's bias on the identity is divided out; the reference keeps it.

    Uncalibrated, as the reference forms it, the central difference through
    points relocated on the planar mesh returns 0.805 for the identity on
    this 42-vertex sphere and 0.9965 on the bundled ico4 grid (second review,
    finding A). Calibrated it is 1 to about 5e-11 on both: composing a zero
    step solves for each vertex's weights in its triangle and renormalizes
    the result, which changes last bits, and the ``2e-5`` step magnifies
    them.
    """
    zero = np.zeros((grid.n_vertices, 2))
    composed = SphericalWarp(grid, delta=1e-5).compose(zero)
    np.testing.assert_allclose(composed.jacobian, 1.0, rtol=0, atol=1e-10)
    uncalibrated = composed._raw_jacobian()
    assert 0.79 < uncalibrated.min() and uncalibrated.max() < 0.82

    left = ico4_grids[0]
    zero = np.zeros((left.n_vertices, 2))
    composed = SphericalWarp(left, delta=1e-5).compose(zero)
    np.testing.assert_allclose(composed.jacobian, 1.0, rtol=0, atol=1e-10)
    uncalibrated = composed._raw_jacobian()
    assert uncalibrated.mean() == pytest.approx(0.9965, abs=5e-4)
    assert 0.995 < uncalibrated.min() and uncalibrated.max() < 0.998


def test_evaluate_conserves_the_mass_of_a_density_on_the_bundled_grid(ico4_grids):
    """A density pushed through small warps keeps its mass; uncalibrated, it loses 0.7%.

    :meth:`Concon.evaluate` transports with the product of the two
    hemispheres' Jacobians, so the identity's bias of 0.9965 on each costs
    ``1 - 0.9965^2``, about 0.7% of the mass (second review, finding A). That
    is a loss of the aligned density's, once, when the final warps are
    applied; the registration's own transport (:meth:`Concon.evaluate_root`)
    renormalizes every trial. Interpolation alone moves the mass of this
    smooth density by 2e-5, so the rest is the Jacobian's.
    """
    lh_grid, rh_grid = ico4_grids
    concon = Concon(lh_grid, rh_grid, delta=1e-5)
    smooth = 1.0 + 0.5 * np.concatenate([lh_grid.vertices[:, 2], rh_grid.vertices[:, 2]])
    density = np.outer(smooth, smooth)
    np.fill_diagonal(density, 0.0)
    mass = (density * concon.area_product).sum()

    calibrated, uncalibrated = [], []
    for hemisphere in (lh_grid, rh_grid):
        displacement = 0.01 * np.stack(
            [np.sin(3 * hemisphere.theta), np.cos(2 * hemisphere.phi) * np.sin(hemisphere.theta)],
            axis=1,
        )
        warp = SphericalWarp(hemisphere, delta=1e-5).compose(displacement)
        calibrated.append(warp)
        uncalibrated.append(_uncalibrated(warp))
    assert not any(warp.folds() for warp in calibrated)

    kept = (concon.evaluate(density, *calibrated) * concon.area_product).sum() / mass
    assert kept == pytest.approx(1.0, abs=1e-3)
    lost = 1 - (concon.evaluate(density, *uncalibrated) * concon.area_product).sum() / mass
    assert 0.005 < lost < 0.01


def test_the_bias_the_calibration_removes_shrinks_under_refinement():
    """Uncalibrated, the identity's Jacobian is not 1 on a coarse mesh, and it should not be.

    The Jacobian is a finite difference of a function interpolated over flat
    triangles, so it carries the mesh's chord-versus-arc error. What has to be
    true is that refining the mesh drives it to 1 -- the reference behaves the
    same way: on its own demo mesh it reports a range of 0.824 to 1.070 for a
    small warp -- and that the calibration removes it at every level.
    """
    errors = []
    for level in (1, 2, 3):
        vertices, faces = icosphere(level)
        mesh = SphericalGrid(vertices, faces, order=2)
        zero = np.zeros((mesh.n_vertices, 2))
        away = np.setdiff1d(np.arange(mesh.n_vertices), mesh.pole_vertices())
        uncalibrated = SphericalWarp(mesh, delta=1e-5).compose(zero)._raw_jacobian()
        errors.append(np.abs(uncalibrated[away] - 1).max())
        calibrated = SphericalWarp(mesh, delta=1e-5).compose(zero).jacobian
        np.testing.assert_allclose(calibrated[away], 1.0, atol=1e-10)
    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < 0.05


def test_vertices_on_the_coordinate_axis_get_a_zero_jacobian():
    """A property of the reference's formulation, not of this port.

    The Jacobian closes with a factor of sin(theta), so a vertex on the axis
    collapses to zero and would lose its whole row and column. The grid the
    package ships puts four vertices exactly there, which is why
    :func:`rotate_off_poles` exists.
    """
    vertices, faces = icosphere(2)
    mesh = SphericalGrid(vertices, faces, order=2)
    poles = mesh.pole_vertices()
    assert poles.size == 2, "this icosphere should have both poles as vertices"

    warp = SphericalWarp(mesh, delta=1e-5)
    jacobian = warp.compose(np.zeros((mesh.n_vertices, 2))).jacobian
    np.testing.assert_allclose(jacobian[poles], 0.0, atol=1e-15)

    rotated = SphericalGrid(rotate_off_poles(vertices), faces, order=2)
    assert rotated.pole_vertices().size == 0
    rotated_jacobian = (
        SphericalWarp(rotated, delta=1e-5).compose(np.zeros((rotated.n_vertices, 2))).jacobian
    )
    assert rotated_jacobian.min() > 0.5


def test_the_bundled_grid_is_rotated_clear_of_the_poles():
    """`align` must not silently drop four vertices of the ico4 grid."""
    from sbci.alignment import _hemisphere_grids

    for grid in _hemisphere_grids(order=2):
        assert grid.pole_vertices().size == 0


def test_align_turns_a_supplied_grid_off_the_poles_and_records_the_turn():
    """As the bundled grid is turned: the warps then carry the turn, which migrate_warp needs.

    align used to refuse such a grid and advise rotate_off_poles; a grid turned
    that way gave warps in a frame nothing recorded, which migrate_warp placed
    by the turn off -- up to 17 degrees for the bundled sphere's. A grid the caller
    turned is recorded when ``grid_rotations`` says so.
    """
    from sbci.alignment import pole_rotation

    vertices, faces = icosphere(2)
    mesh = SphericalGrid(vertices, faces, order=2)
    n = 2 * mesh.n_vertices
    rng = np.random.default_rng(2)
    matrix = rng.random((n, n))
    matrix = matrix + matrix.T
    turn = pole_rotation(vertices)
    options = dict(order=2, max_iterations=1, template_iterations=1)
    result = align([matrix, matrix], grids=(mesh, mesh), **options)
    for rotation in (
        *result.grid_rotations,
        result.warps[0].lh_rotation,
        result.warps[1].rh_rotation,
    ):
        np.testing.assert_allclose(rotation, turn)
    turned = SphericalGrid(vertices @ turn.T, faces, order=2)
    told = align([matrix, matrix], grids=(turned, turned), grid_rotations=(turn, turn), **options)
    np.testing.assert_allclose(told.warps[0].lh_rotation, turn)
    with pytest.raises(ValueError, match="pass grids="):
        align([matrix, matrix], grid_rotations=(turn, turn), **options)


def test_a_composed_warp_stays_on_the_sphere(grid):
    displacement = 0.02 * np.stack([np.sin(3 * grid.theta), np.cos(2 * grid.phi)], axis=1)
    composed = SphericalWarp(grid, delta=1e-5).compose(displacement)
    np.testing.assert_allclose(np.linalg.norm(composed.vertices, axis=1), 1.0, atol=1e-12)
    assert composed.jacobian.min() > 0


@pytest.fixture(scope="module")
def pair(grid):
    """Two hemispheres and a few synthetic connectomes on them."""
    rng = np.random.default_rng(1)
    n = 2 * grid.n_vertices
    densities = []
    for _ in range(3):
        matrix = rng.random((n, n))
        matrix = matrix + matrix.T
        np.fill_diagonal(matrix, 0.0)
        densities.append(matrix)
    return grid, densities


def test_the_template_is_a_unit_square_root_density(pair):
    grid, densities = pair
    encore = Encore(grid, grid, max_iterations=3, delta=1e-5)
    template = encore.template(densities, iterations=4)
    mass = (template**2 * encore.area_product).sum()
    assert mass == pytest.approx(1.0, rel=1e-9)
    assert template.min() >= 0


def test_registering_a_connectome_to_itself_costs_nothing(pair):
    grid, densities = pair
    encore = Encore(grid, grid, max_iterations=3, delta=1e-5)
    _, _, _, cost = encore.register(densities[0], densities[0])
    assert cost == pytest.approx(0.0, abs=1e-12)


def test_registration_does_not_increase_its_own_cost(pair):
    grid, densities = pair
    encore = Encore(grid, grid, step=0.05, max_iterations=5, delta=1e-5)
    before = (
        (encore.root(densities[0]) - encore.root(densities[1])) ** 2 * encore.area_product
    ).sum()
    _, _, _, after = encore.register(densities[0], densities[1])
    assert after <= before + 1e-12


def test_a_step_too_long_is_halved_rather_than_ending_the_registration(pair):
    """The reference stops at the first non-improving step; the port halves it first."""
    grid, densities = pair
    before = (
        (Encore(grid, grid).root(densities[0]) - Encore(grid, grid).root(densities[1])) ** 2
        * Encore(grid, grid).area_product
    ).sum()
    reference = Encore(grid, grid, step=5.0, max_iterations=3, delta=1e-5, backtracks=0)
    _, _, _, stuck = reference.register(densities[0], densities[1])
    assert stuck == pytest.approx(before)  # a step this long overshoots, and the reference gives up
    halving = Encore(grid, grid, step=5.0, max_iterations=3, delta=1e-5, backtracks=8)
    _, _, _, moved = halving.register(densities[0], densities[1])
    assert moved < before - 1e-9


def test_a_default_step_registration_lowers_the_cost_with_the_calibrated_jacobian(pair):
    """The calibration rescales the Jacobian field; the descent must still make progress.

    On this 42-vertex sphere the uncalibrated identity is 0.805, so before the
    second review's finding A the aligned density came back with 65% of its
    mass; now its Jacobians sit around 1 and the mass is kept.
    """
    grid, densities = pair
    encore = Encore(grid, grid, step=0.05, max_iterations=5, delta=1e-5)
    before = (
        (encore.root(densities[0]) - encore.root(densities[1])) ** 2 * encore.area_product
    ).sum()
    aligned, lh_warp, rh_warp, after = encore.register(densities[0], densities[1])
    assert after < before - 1e-6
    for warp in (lh_warp, rh_warp):
        assert 0.9 < warp.jacobian.min() and warp.jacobian.max() < 1.1
    mass = (densities[1] * encore.area_product).sum()
    assert (aligned * encore.area_product).sum() == pytest.approx(mass, rel=0.01)


def test_a_density_with_a_nonzero_diagonal_registers_like_one_without(pair):
    """The diagonal is not part of the density, so it must not change a registration.

    Before the second review's finding B, ``root`` kept it: the starting cost
    then carried the fixed density's whole diagonal as a residual that no
    trial image -- all of which come from :meth:`Concon.evaluate_root`, which
    zeroes it -- could remove, and every step was refused.
    """
    grid, densities = pair
    encore = Encore(grid, grid, step=0.05, max_iterations=5, delta=1e-5)
    with_diagonal = [density + 3.0 * np.eye(density.shape[0]) for density in densities[:2]]
    untouched = [density.copy() for density in with_diagonal]

    clean = encore.register(densities[0], densities[1])
    dirty = encore.register(*with_diagonal)
    before = (
        (encore.root(with_diagonal[0]) - encore.root(with_diagonal[1])) ** 2 * encore.area_product
    ).sum()
    assert dirty[3] < before - 1e-6
    np.testing.assert_array_equal(dirty[0], clean[0])
    for mine, theirs in zip(dirty[1:3], clean[1:3], strict=True):
        np.testing.assert_array_equal(mine.vertices, theirs.vertices)
        np.testing.assert_array_equal(mine.jacobian, theirs.jacobian)
    assert dirty[3] == clean[3]
    for given, kept in zip(with_diagonal, untouched, strict=True):
        np.testing.assert_array_equal(given, kept)  # root() and register() work on copies
    # the template and align() go through root() as well
    np.testing.assert_array_equal(encore.root(with_diagonal[0]), encore.root(densities[0]))
    np.testing.assert_array_equal(
        encore.template(with_diagonal, iterations=2), encore.template(densities[:2], iterations=2)
    )


def test_align_records_a_cost_trace_per_subject(pair):
    from sbci.alignment import align

    grid, densities = pair
    result = align(densities[:2], grids=(grid, grid), max_iterations=3, template_iterations=1)
    assert len(result.traces) == 2
    for trace, final in zip(result.traces, result.costs, strict=True):
        assert trace.ndim == 1 and trace.size >= 1 and trace[-1] == pytest.approx(final)
        assert np.all(np.diff(trace) <= 1e-12)  # every accepted step lowers the cost


def test_evaluate_through_the_identity_warp_returns_the_input(pair):
    grid, densities = pair
    concon = Concon(grid, grid, delta=1e-5)
    identity = SphericalWarp(grid, delta=1e-5)
    expected = densities[0].copy()
    np.fill_diagonal(expected, 0.0)
    np.testing.assert_allclose(
        concon.evaluate(densities[0], identity, identity), expected, atol=1e-10
    )


def test_align_returns_one_warp_per_subject(pair):
    grid, densities = pair
    result = align(densities, grids=(grid, grid), order=2, max_iterations=3, delta=1e-5)
    assert isinstance(result, Alignment)
    assert len(result.warps) == len(densities)
    assert len(result.aligned) == len(densities)
    assert all(a.shape == densities[0].shape for a in result.aligned)
    assert all(np.isfinite(c) for c in result.costs)


def test_align_validates_its_arguments(pair):
    grid, densities = pair
    with pytest.raises(ValueError, match="method must be one of"):
        align(densities, method="affine")
    with pytest.raises(ValueError, match="at least two"):
        align(densities[:1])
    with pytest.raises(ValueError, match="at least one"):
        align([])
    # one connectome is enough once there is a template to register it onto
    template = Encore(grid, grid).root(densities[0])
    single = align(densities[:1], template=template, grids=(grid, grid), max_iterations=1)
    assert len(single.warps) == 1 and len(single.aligned) == 1
    with pytest.raises(ValueError, match="different grids"):
        align([densities[0], densities[1][:-2, :-2]])
    with pytest.raises(ValueError, match="but the grid has"):
        align([densities[0][:6, :6], densities[1][:6, :6]], grids=(grid, grid))


def test_warps_round_trip_through_save_and_load(tmp_path, grid):
    """A warp saved and loaded is the warp: its images, Jacobians and the frame it lives in."""
    displacement = 0.01 * np.stack([np.sin(grid.theta), np.cos(grid.phi)], axis=1)
    composed = SphericalWarp(grid, delta=1e-5).compose(displacement)
    warp = Warp(composed.vertices, composed.jacobian, composed.vertices, composed.jacobian)
    np.testing.assert_array_equal(warp.lh_rotation, np.eye(3))  # the grid's own frame by default

    path = warp.save(tmp_path / "sub-toy_warp.npz")
    back = Warp.load(path)
    np.testing.assert_array_equal(back.lh_vertices, warp.lh_vertices)
    np.testing.assert_array_equal(back.lh_jacobian, warp.lh_jacobian)
    np.testing.assert_array_equal(back.rh_vertices, warp.rh_vertices)
    np.testing.assert_array_equal(back.rh_jacobian, warp.rh_jacobian)
    np.testing.assert_array_equal(back.lh_rotation, np.eye(3))
    np.testing.assert_array_equal(back.rh_rotation, np.eye(3))

    # the grid rotations travel with the warp (second review, finding C)
    lh_rotation, rh_rotation = _rotation_about_y(0.3), _rotation_about_y(0.7)
    rotated = Warp(
        composed.vertices,
        composed.jacobian,
        composed.vertices,
        composed.jacobian,
        lh_rotation=lh_rotation,
        rh_rotation=rh_rotation,
    )
    back = Warp.load(rotated.save(tmp_path / "sub-rotated_warp.npz"))
    np.testing.assert_array_equal(back.lh_rotation, lh_rotation)
    np.testing.assert_array_equal(back.rh_rotation, rh_rotation)


def _rotation_about_y(angle):
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]])


def test_a_warp_saved_before_the_rotations_were_kept_still_loads(tmp_path, grid):
    """A file holding only the four original arrays reads back in the grid's own frame."""
    path = tmp_path / "sub-old_warp.npz"
    ones = np.ones(grid.n_vertices)
    np.savez_compressed(
        path,
        lh_vertices=grid.vertices,
        lh_jacobian=ones,
        rh_vertices=grid.vertices,
        rh_jacobian=ones,
    )
    old = Warp.load(path)
    np.testing.assert_array_equal(old.lh_vertices, grid.vertices)
    np.testing.assert_array_equal(old.lh_rotation, np.eye(3))
    np.testing.assert_array_equal(old.rh_rotation, np.eye(3))
    assert old.grid_digest is None


def test_every_turn_of_the_bundled_sphere_has_the_bundled_digest():
    """The digest names the grid in its file's frame, whatever turn took it off the poles."""
    from types import SimpleNamespace

    from sbci.alignment import _hemisphere_grids, bundled_grid_digest, grid_digest

    (lh, rh), rotations = _hemisphere_grids(1, return_rotations=True)
    assert not np.allclose(rotations[0], np.eye(3))
    assert grid_digest(lh, rh, rotations) == bundled_grid_digest()
    assert grid_digest(*_hemisphere_grids(1, rotate=False)) == bundled_grid_digest()  # ConSEAL's
    assert grid_digest(lh, rh) != bundled_grid_digest()  # turned, and the turn not recorded
    nudged = normalize_rows(lh.vertices + 1e-4 * np.random.default_rng(0).normal(size=(2562, 3)))
    for other in (
        SimpleNamespace(vertices=nudged, faces=lh.faces),
        SimpleNamespace(vertices=lh.vertices, faces=lh.faces[:, ::-1]),
    ):
        assert grid_digest(other, rh, rotations) != bundled_grid_digest()


def test_align_records_its_grid_in_every_warp_and_the_file(pair, tmp_path):
    """So migrate_warp can tell a warp of the bundled sphere from one of another grid."""
    from sbci.alignment import grid_digest

    grid, densities = pair
    result = align(densities[:2], grids=(grid, grid), max_iterations=1)
    assert all(warp.grid_digest == grid_digest(grid, grid) for warp in result.warps)
    back = Warp.load(result.warps[0].save(tmp_path / "sub-toy_warp"))
    assert back.grid_digest == result.warps[0].grid_digest


def test_save_returns_the_file_numpy_wrote(tmp_path, grid):
    """``np.savez_compressed`` adds ``.npz`` to a name without it; the returned path must exist."""
    ones = np.ones(grid.n_vertices)
    warp = Warp(grid.vertices, ones, grid.vertices, ones)
    path = warp.save(tmp_path / "sub-toy_warp")
    assert path == tmp_path / "sub-toy_warp.npz" and path.exists()
    np.testing.assert_array_equal(Warp.load(path).lh_vertices, grid.vertices)
    assert warp.save(tmp_path / "sub-toy_warp.npz") == tmp_path / "sub-toy_warp.npz"


# --- the derivative operators, against derivatives we know ----------------


@pytest.fixture(scope="module")
def flat_patch():
    """A triangulated unit square in the z = 0 plane, with a constant frame."""
    n = 15
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    vertices = np.stack([u.ravel(), v.ravel(), np.zeros(u.size)], axis=1)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            faces += [[a, b, d], [a, d, c]]
    e1 = np.tile([1.0, 0.0, 0.0], (vertices.shape[0], 1))
    e2 = np.tile([0.0, 1.0, 0.0], (vertices.shape[0], 1))
    return vertices, np.array(faces), e1, e2


@pytest.mark.parametrize(
    ("label", "coefficients"),
    [
        ("f = x", (1.0, 0.0)),
        ("f = y", (0.0, 1.0)),
        ("f = 3x + 2y", (3.0, 2.0)),
        ("f = 0", (0.0, 0.0)),
    ],
)
def test_the_gradient_of_a_linear_field_is_exact(flat_patch, label, coefficients):
    """A linear field is represented exactly, so its gradient must be exact.

    ``f(x) = x`` has to come back as 1 everywhere, not 1 to a few digits.
    """
    vertices, faces, e1, e2 = flat_patch
    first, second = gradient_operators(vertices, faces, e1, e2)
    a, b = coefficients
    field = a * vertices[:, 0] + b * vertices[:, 1] + 5.0

    np.testing.assert_allclose(first @ field, a, atol=1e-12)
    np.testing.assert_allclose(second @ field, b, atol=1e-12)


def test_a_constant_field_has_no_gradient(flat_patch):
    vertices, faces, e1, e2 = flat_patch
    first, second = gradient_operators(vertices, faces, e1, e2)
    constant = np.full(vertices.shape[0], -3.25)
    np.testing.assert_allclose(first @ constant, 0.0, atol=1e-12)
    np.testing.assert_allclose(second @ constant, 0.0, atol=1e-12)


def _sphere_fields(grid):
    """Coordinate functions with their closed-form surface gradients."""
    theta, phi = grid.theta, grid.phi
    return {
        "z": (grid.vertices[:, 2], -np.sin(theta), np.zeros_like(theta)),
        "x": (grid.vertices[:, 0], np.cos(theta) * np.cos(phi), -np.sin(phi)),
        "y": (grid.vertices[:, 1], np.cos(theta) * np.sin(phi), np.cos(phi)),
    }


@pytest.mark.parametrize("name", ["z", "x", "y"])
def test_the_analytic_gradient_converges_on_the_sphere(name):
    """Refining the mesh must drive the error to zero against the closed form."""
    errors = []
    for level in (2, 3, 4):
        vertices, faces = icosphere(level)
        grid = SphericalGrid(rotate_off_poles(vertices), faces, order=2)
        first, second = grid.gradients
        field, truth_1, truth_2 = _sphere_fields(grid)[name]
        errors.append(
            max(np.abs(first @ field - truth_1).max(), np.abs(second @ field - truth_2).max())
        )
    assert errors[0] > errors[1] > errors[2], errors
    assert errors[-1] < 0.01


@pytest.mark.parametrize("name", ["z", "x", "y"])
def test_the_reference_difference_converges_on_the_sphere(name):
    """The reference's estimator has to converge too, or the port is wrong."""
    from sbci.alignment import Concon

    errors = []
    for level in (2, 3):
        vertices, faces = icosphere(level)
        grid = SphericalGrid(rotate_off_poles(vertices), faces, order=2)
        field, truth_1, _ = _sphere_fields(grid)[name]
        n = grid.n_vertices

        concon = Concon(grid, grid, delta=1e-5, derivative="difference")
        block = np.tile(np.concatenate([field, field])[:, None], (1, 2 * n))
        errors.append(np.abs(concon.derivative(block)[0][:n, 0] - truth_1).max())
    assert errors[1] < errors[0]
    assert errors[-1] < 0.05


def test_the_two_derivative_paths_agree_on_a_smooth_field():
    """They estimate the same quantity; on a smooth field they must show it."""
    from sbci.alignment import Concon

    vertices, faces = icosphere(2)
    grid = SphericalGrid(rotate_off_poles(vertices), faces, order=2)
    theta = np.concatenate([grid.theta, grid.theta])
    smooth = np.outer(1 + np.cos(theta), 1 + np.cos(theta))

    analytic = Concon(grid, grid, derivative="analytic").derivative(smooth)[0]
    difference = Concon(grid, grid, delta=1e-5, derivative="difference").derivative(smooth)[0]
    assert np.corrcoef(analytic.ravel(), difference.ravel())[0, 1] > 0.999


def test_an_unknown_derivative_method_is_refused():
    from sbci.alignment import Concon

    vertices, faces = icosphere(1)
    grid = SphericalGrid(rotate_off_poles(vertices), faces, order=2)
    with pytest.raises(ValueError, match="analytic.*difference"):
        Concon(grid, grid, derivative="spectral")


def test_the_tree_search_finds_the_same_face_as_the_exhaustive_one(grid):
    """The k-d-tree narrowing must never pick a different face than testing every face."""
    rng = np.random.default_rng(13)
    points = rng.normal(size=(2000, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    query = MeshQuery(grid.vertices, grid.faces)
    _, _, faces = query.query_faces(points)
    assert np.array_equal(faces, query._exact_faces(points))


def test_pole_rotation_is_the_rotation_rotate_off_poles_applies():
    vertices, _ = icosphere(1)
    rotation = pole_rotation(vertices)
    assert np.allclose(rotation @ rotation.T, np.eye(3))
    np.testing.assert_allclose(rotate_off_poles(vertices), vertices @ rotation.T)
    np.testing.assert_allclose(rotate_off_poles(vertices) @ rotation, vertices, atol=1e-12)


def test_one_subject_registers_onto_another(pair):
    """template=<connectome> moves the listed subject onto that one, which stays where it is."""
    from sbci.alignment import Encore

    grid, densities = pair
    fixed, moving = densities[0], densities[1]

    class _Fixed:  # anything with .dense(), as a ContinuousConnectome has
        def dense(self):
            return fixed

    result = align([moving], template=_Fixed(), grids=(grid, grid), max_iterations=2)
    np.testing.assert_allclose(result.template, Encore(grid, grid).root(fixed))
    assert len(result.warps) == 1 and len(result.aligned) == 1
    assert result.traces[0][0] > 0 and result.costs[0] <= result.traces[0][0]
    # the fixed subject is already on the template, so registering it there costs nothing
    same = align([fixed], template=_Fixed(), grids=(grid, grid), max_iterations=1)
    assert same.traces[0][0] == pytest.approx(0.0, abs=1e-12)


def test_align_refuses_a_misshapen_template_and_a_negative_density(pair):
    grid, densities = pair
    n = 2 * grid.n_vertices
    with pytest.raises(ValueError, match="template"):
        align(densities, template=np.ones(n), grids=(grid, grid), max_iterations=1)
    with pytest.raises(ValueError, match="nonnegative"):
        align([densities[0], -densities[1]], grids=(grid, grid), max_iterations=1)


def test_a_custom_grid_records_the_identity_rotation(pair):
    """Warps live in the grid's frame; a grid built off the poles records no rotation."""
    grid, densities = pair
    result = align(densities[:2], grids=(grid, grid), max_iterations=1)
    lh, rh = result.grid_rotations
    assert np.allclose(lh, np.eye(3)) and np.allclose(rh, np.eye(3))
    for warp in result.warps:
        np.testing.assert_array_equal(warp.lh_rotation, np.eye(3))
        np.testing.assert_array_equal(warp.rh_rotation, np.eye(3))


def test_align_records_the_grid_rotations_in_every_warp(pair, monkeypatch):
    """Each warp holds what ``Alignment.grid_rotations`` holds, so a saved warp keeps its frame.

    The bundled grids are stood in for by the toy grid, with two rotations of
    the kind :func:`rotate_off_poles` applies (second review, finding C).
    """
    from sbci import alignment

    grid, densities = pair
    lh_rotation, rh_rotation = _rotation_about_y(0.3), _rotation_about_y(0.7)

    def toy_hemispheres(order, rotate=True, return_rotations=False):
        return ((grid, grid), (lh_rotation, rh_rotation)) if return_rotations else (grid, grid)

    monkeypatch.setattr(alignment, "_hemisphere_grids", toy_hemispheres)
    result = align(densities[:2], max_iterations=1, template_iterations=1)
    np.testing.assert_array_equal(result.grid_rotations[0], lh_rotation)
    np.testing.assert_array_equal(result.grid_rotations[1], rh_rotation)
    assert len(result.warps) == 2
    for warp in result.warps:
        np.testing.assert_array_equal(warp.lh_rotation, lh_rotation)
        np.testing.assert_array_equal(warp.rh_rotation, rh_rotation)


def test_the_threaded_sparse_product_is_bit_for_bit_the_single_call():
    """Row blocks in threads accumulate every output row exactly as one call does."""
    from scipy import sparse

    from sbci.alignment import PARALLEL_ELEMENTS, sparse_times_dense

    rng = np.random.default_rng(23)
    n = 700
    matrix = sparse.random(n, n, density=0.02, random_state=24, format="csr")
    dense = rng.standard_normal((n, n))
    assert dense.size < PARALLEL_ELEMENTS
    single = np.asarray(matrix @ dense)
    np.testing.assert_array_equal(sparse_times_dense(matrix, dense), single)  # small: one call
    forced = sparse_times_dense(matrix, dense, threads=4)
    np.testing.assert_array_equal(forced, single)  # still one call, below the threshold
    big = rng.standard_normal((n, (PARALLEL_ELEMENTS // n) + 1))
    np.testing.assert_array_equal(
        sparse_times_dense(matrix, big, threads=3), np.asarray(matrix @ big)
    )
    np.testing.assert_array_equal(
        sparse_times_dense(matrix.T.tocsc(), big, threads=2), np.asarray(matrix.T @ big)
    )
    fortran = np.asfortranarray(big)
    np.testing.assert_array_equal(
        sparse_times_dense(matrix, fortran, threads=2), np.asarray(matrix @ big)
    )


def test_an_empty_cohort_is_refused_however_it_is_passed():
    with pytest.raises(ValueError, match="at least one connectome"):
        align([])
    with pytest.raises(ValueError, match="at least one connectome"):
        align(np.zeros((0, 4, 4)))


# --- the Legendre recurrence, the root normalization and folding steps ------
#
# Two things the reference does that the port corrects, and one check the
# reference does not make. ``test_matlab_reference.py`` puts the first two back
# into the port's output for its comparison with MATLAB: the recurrence into the
# divergence, and the normalization's order by renormalizing MATLAB's result.


def _normalized_legendre(degree, theta):
    """``P~_l^m(cos theta)`` for ``m = 0..l`` with the harmonic normalization."""
    from scipy.special import factorial, lpmv

    order = np.arange(degree + 1)[:, None]
    normalization = np.sqrt(
        ((2 * degree + 1) / (4 * np.pi)) * (factorial(degree - order) / factorial(degree + order))
    )
    return normalization * np.stack([lpmv(m, degree, np.cos(theta)) for m in range(degree + 1)])


@pytest.mark.parametrize("degree", [1, 2, 3, 6, 15])
def test_the_legendre_derivatives_match_finite_differences(degree):
    """Both derivatives in theta, at every order, against central differences of the values.

    The reference's recurrence writes the ``m = -1`` member as if the functions
    were unnormalized, so its ``m = 0`` first derivative is scaled by
    ``(1 + 1/(l(l+1))) / 2`` and its second derivative is wrong below the top
    order.
    """
    theta = np.linspace(0.3, np.pi - 0.3, 41)  # away from the poles
    h1, h2 = 1e-5, 1e-4
    values = _normalized_legendre(degree, theta)
    plus, minus = _normalized_legendre(degree, theta + h1), _normalized_legendre(degree, theta - h1)
    first_fd = (plus - minus) / (2 * h1)
    plus, minus = _normalized_legendre(degree, theta + h2), _normalized_legendre(degree, theta - h2)
    second_fd = (plus - 2 * values + minus) / h2**2

    second, first, got = _legendre_derivatives(degree, theta)
    np.testing.assert_allclose(got, values, rtol=1e-12)
    np.testing.assert_allclose(first, first_fd, rtol=1e-6, atol=1e-6 * np.abs(first_fd).max())
    np.testing.assert_allclose(second, second_fd, rtol=1e-5, atol=1e-5 * np.abs(second_fd).max())


def test_the_divergence_of_a_zonal_field_is_exact():
    """The reference's recurrence scales it at m = 0; normalizing the fields does not undo that.

    The zonal gradient field ``grad Y_l0 / ||grad Y_l0||`` has divergence
    ``-l(l+1) Y_l0 / ||grad Y_l0||`` in the area-weighted norm the basis uses:
    at degree 1 that is ``-2 cos(theta) / sqrt(sum sin(theta)^2 areas)``. The
    reference's comes out 4/3 of it at degree 1 and 24/13 at degree 3.
    """
    vertices, faces = icosphere(2)
    vertices = rotate_off_poles(vertices)
    corrected = SphericalGrid(vertices, faces, order=3)

    cos, sin, areas = np.cos(corrected.theta), np.sin(corrected.theta), corrected.areas
    degree_1 = -2 * cos / np.sqrt((sin**2 * areas).sum())
    legendre_3 = (5 * cos**3 - 3 * cos) / 2
    d_legendre_3 = -sin * (15 * cos**2 - 3) / 2
    degree_3 = -12 * legendre_3 / np.sqrt((d_legendre_3**2 * areas).sum())
    # degree 1, m = 0 is column 0; degree 3, m = 0 follows the 3 + 5 fields of degrees 1 and 2
    np.testing.assert_allclose(corrected.laplacian[:, 0], degree_1, atol=1e-13)
    np.testing.assert_allclose(corrected.laplacian[:, 8], degree_3, atol=1e-13)


def test_evaluate_root_keeps_unit_norm_once_the_diagonal_is_zeroed():
    """Interpolation puts mass on the diagonal; normalizing before zeroing it loses that mass.

    A density concentrated near the diagonal -- each vertex connected to its
    neighbours -- shows it most. ``Concon.m`` normalizes first, and its
    result comes back short of unit norm; zeroing first, the port's does not.
    """
    vertices, faces = icosphere(2)
    grid = SphericalGrid(rotate_off_poles(vertices), faces, order=2)
    points = np.vstack([grid.vertices, grid.vertices])
    distance = np.arccos(np.clip(points @ points.T, -1.0, 1.0))
    local = np.exp(-(distance**2) / (2 * 0.25**2))
    np.fill_diagonal(local, 0.0)
    displacement = 0.05 * np.stack([np.sin(3 * grid.theta), np.cos(2 * grid.phi)], axis=1)
    warp = SphericalWarp(grid, delta=1e-5).compose(displacement)
    assert not warp.folds()

    corrected = Concon(grid, grid, delta=1e-5)
    root = np.sqrt(local / (local * corrected.area_product).sum())

    def norm(q):
        return (q**2 * corrected.area_product).sum()

    transported = corrected.evaluate_root(root, warp, warp)
    assert norm(transported) == pytest.approx(1.0, abs=1e-12)
    assert np.abs(np.diag(transported)).max() == 0.0
    # nothing left off the diagonal: zeros, not a division by zero
    nothing = corrected.evaluate_root(np.zeros_like(root), warp, warp)
    np.testing.assert_array_equal(nothing, 0.0)


def test_a_step_that_folds_a_face_is_refused(monkeypatch):
    """A flipped face has a positive Jacobian (an absolute value), so the reference accepts it.

    The port refuses such a trial like a cost increase. At the reviewer's setting -- a step
    of 2 with two halvings, order 6 on a coarse mesh -- trials fold, each is refused, and the
    warps returned fold nothing; told that every trial folds, the registration takes no step.
    """
    vertices, faces = icosphere(1)
    grid = SphericalGrid(rotate_off_poles(vertices), faces, order=6)
    rng = np.random.default_rng(5)
    n = 2 * grid.n_vertices
    densities = []
    for _ in range(2):
        matrix = rng.random((n, n))
        matrix = matrix + matrix.T
        np.fill_diagonal(matrix, 0.0)
        densities.append(matrix)
    encore = Encore(grid, grid, step=2.0, backtracks=2, max_iterations=5, delta=1e-5)
    before = (
        (encore.root(densities[0]) - encore.root(densities[1])) ** 2 * encore.area_product
    ).sum()

    met = []
    real_folds = SphericalWarp.folds

    def counted(self):
        folded = real_folds(self)
        met.append(folded)
        return folded

    monkeypatch.setattr(SphericalWarp, "folds", counted)
    _, lh_warp, rh_warp, after = encore.register(densities[0], densities[1])
    assert any(met)  # trials that folded were met, and refused
    assert not triangles_fold(lh_warp.vertices, grid.faces)
    assert not triangles_fold(rh_warp.vertices, grid.faces)
    assert after < before

    monkeypatch.setattr(SphericalWarp, "folds", lambda self: True)
    _, lh_refused, rh_refused, cost = encore.register(densities[0], densities[1])
    np.testing.assert_array_equal(lh_refused.vertices, grid.vertices)
    np.testing.assert_array_equal(rh_refused.vertices, grid.vertices)
    assert cost == pytest.approx(before)


def test_the_fold_check_leaves_a_default_step_registration_untouched(pair, monkeypatch):
    """At the default step no trial folds, so the check may not change a single bit."""
    grid, densities = pair
    encore = Encore(grid, grid, step=0.05, max_iterations=5, delta=1e-5)
    checked = encore.register(densities[0], densities[1])
    monkeypatch.setattr(SphericalWarp, "folds", lambda self: False)
    unchecked = encore.register(densities[0], densities[1])

    np.testing.assert_array_equal(checked[0], unchecked[0])
    for mine, theirs in zip(checked[1:3], unchecked[1:3], strict=True):
        np.testing.assert_array_equal(mine.vertices, theirs.vertices)
        np.testing.assert_array_equal(mine.jacobian, theirs.jacobian)
    assert checked[3] == unchecked[3]


def test_a_mesh_wound_inward_is_tested_for_folds_with_its_faces_reversed(grid):
    """The fold test assumes outward faces; an inward mesh is a valid grid everywhere else."""
    inward = SphericalGrid(grid.vertices, grid.faces[:, ::-1], order=2)
    assert triangles_fold(inward.vertices, inward.faces)
    assert not SphericalWarp(inward, delta=1e-5).folds()
    smooth = 0.02 * np.stack([np.sin(3 * grid.theta), np.cos(2 * grid.phi)], axis=1)
    rough = 0.3 * np.random.default_rng(8).normal(size=(grid.n_vertices, 2))
    for displacement, expected in ((smooth, False), (rough, True)):
        outward = SphericalWarp(grid, delta=1e-5).compose(displacement)
        reversed_faces = SphericalWarp(inward, delta=1e-5).compose(displacement)
        assert outward.folds() is expected
        assert reversed_faces.folds() is expected


# --- the third review: the basis on the axis, the clearance from it, empty densities ------


@pytest.mark.parametrize("degree", [1, 2, 3, 6, 15])
def test_the_m1_fields_at_a_pole_are_the_gradient_of_a_smooth_function(degree):
    """``P~_l^1(cos theta) cos(phi)`` is ``-N x P_l'(z)``, so its gradient at ``z = +-1`` is fixed.

    It is ``-N P_l'(+-1)`` times the x axis, and the sine field's the same
    times the y axis, whatever phi the pole was given: equal in size and
    orthogonal. The reference's clamp on ``sin(theta)`` drops their
    phi-components there instead; at ``phi = pi``, which atan2 gives the
    bundled sphere's poles, the sine field vanishes and the cosine field
    keeps its size (third review).
    """
    theta = np.array([0.0, 0.0, 0.0, 0.0, np.pi, np.pi, np.pi])
    phi = np.array([np.pi, 0.0, np.pi / 2, 4.0, np.pi, 0.0, 2.0])
    e1 = np.stack(
        [np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)], axis=1
    )
    e2 = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], axis=1)
    z = np.cos(theta)  # exactly +1 or -1, where P_l'(z) = z^(l+1) l(l+1)/2
    normalization = np.sqrt((2 * degree + 1) / (4 * np.pi * degree * (degree + 1)))
    slope = normalization * z ** (degree + 1) * degree * (degree + 1) / 2

    def vectors(gradient):
        return [gradient[0, k][:, None] * e1 + gradient[1, k][:, None] * e2 for k in (1, 2)]

    gradient, _ = _harmonic_derivatives(degree, theta, phi)
    cosine, sine = vectors(gradient)
    tolerance = 1e-12 * np.abs(slope).max()
    np.testing.assert_allclose(cosine, -slope[:, None] * np.eye(3)[0], rtol=0, atol=tolerance)
    np.testing.assert_allclose(sine, -slope[:, None] * np.eye(3)[1], rtol=0, atol=tolerance)
    np.testing.assert_allclose(
        np.linalg.norm(sine, axis=1), np.linalg.norm(cosine, axis=1), rtol=1e-9
    )
    assert np.abs((cosine * sine).sum(axis=1)).max() <= tolerance * np.abs(slope).max()
    # every other field of the degree has no gradient on the axis
    assert np.abs(gradient[:, [0, *range(3, 2 * degree + 1)]]).max() <= tolerance


def _faithful_cos(exact_cos):
    """``cos`` as a faithfully rounded one may give it: the double beside +-1 off the axis.

    Where the cosine of a point off the axis (``sin`` not zero) rounds to +1 or -1, it
    returns the other double around the true value, ``+-(1 - 2^-53)``, which a faithful
    rounding allows; CI's numpy 1.24.0 gave that at 1e-9 from the south pole.
    """

    def cos(x):
        value = exact_cos(x)
        nudge = (np.abs(value) == 1.0) & (np.sin(x) != 0.0)
        return np.where(nudge, value - np.sign(value) * 2.0**-53, value)

    return cos


@pytest.mark.parametrize("cosine", ["numpy", "faithful"])
@pytest.mark.parametrize("degree", [1, 6, 15])
def test_the_phi_component_is_right_at_any_distance_from_the_axis(degree, cosine, monkeypatch):
    """Near the axis ``P_l^1 / sin(theta)`` loses digits to ``cos(theta)`` rounding towards 1.

    Checked against ``P~_l^1 / sin = -N P_l'(cos)`` and ``P~_l^2 / sin =
    N sin P_l''(cos)``, which have no 0/0: the quotient alone is 5% off for
    ``m = 1`` 2e-8 from the axis, and the reference's clamp 90% off 1e-6
    from it, so within 1e-5 the ``m = 1`` term is the limit instead. Just
    outside, the quotient is good to about 1e-6, ``eps / sin(theta)^2``.

    ``faithful`` gives the harmonics a cosine that rounds to the double beside
    +-1 next to the axis, as CI's numpy 1.24.0 did at 1e-9 from the south
    pole. Without :func:`sbci.alignment._axis_cosine` the ``m = 2`` term came
    out 222 times its size there, and at the pole itself, where ``sin`` is
    1.2e-16, larger than anywhere else.
    """
    from numpy.polynomial.legendre import Legendre
    from scipy.special import factorial

    distance = np.array([0.0, 1e-9, 2e-8, 1e-7, 1e-6, 9e-6, 1.1e-5, 1e-4, 1e-2, 0.5])
    theta = np.concatenate([distance, np.pi - distance])
    if cosine == "faithful":
        monkeypatch.setattr(np, "cos", _faithful_cos(np.cos))
        assert np.cos(np.pi - 1e-9) == -1.0 + 2.0**-53  # what CI's numpy 1.24.0 gave
    gradient, _ = _harmonic_derivatives(degree, theta, np.zeros_like(theta))
    monkeypatch.undo()
    # at phi = 0 the sine slot 2m carries m P~_l^m / sin(theta) as its phi-component
    for m, tolerance in ((1, 1e-5), (2, 1e-6)):
        if m > degree:
            continue
        normalization = np.sqrt(
            (2 * degree + 1) / (4 * np.pi) * factorial(degree - m) / factorial(degree + m)
        )
        derivative = Legendre.basis(degree).deriv(m)(np.cos(theta))
        exact = m * normalization * derivative * (-1.0 if m == 1 else np.sin(theta))
        np.testing.assert_allclose(
            gradient[1, 2 * m], exact, rtol=tolerance, atol=tolerance * np.abs(exact).max()
        )


def test_the_basis_at_a_pole_does_not_depend_on_the_phi_it_was_given():
    """The bundled sphere unrotated, as ConSEAL's default grids are, puts a vertex on each pole.

    atan2 gives those vertices, ``(-0, -0, +-1)``, ``phi = pi``; ``(0, 0,
    +-1)`` would get 0, and a y of 1e-300 pi/2 -- the same points. With the
    reference's clamp the 15 ``m = 1`` sine fields and their 15 rotated
    partners, 30 of the 510, vanished at the poles while their cosine
    partners kept their size, and which ones vanished depended on phi (third
    review). Now every field is one vector there whatever phi the pole has,
    and the two ``m = 1`` fields of a degree are orthogonal and of one size --
    up to the grid's own quadrature, which tells their norms apart by 1e-5:
    the file's ico4 sphere is five-fold symmetric about the axis only to
    1e-4.
    """
    from sbci.alignment import _hemisphere_grids

    bundled = _hemisphere_grids(1, rotate=False)[0]
    poles = np.flatnonzero(np.sin(bundled.theta) < 1e-8)
    assert poles.tolist() == [0, 11] and np.all(bundled.phi[poles] == np.pi)
    cosine = np.array([degree**2 for degree in range(1, 16)])  # (degree, m = 1) cosine fields
    sine = cosine + 1
    rotated = 255  # the rotated partner of field k is field k + 255

    def at_poles(x, y):
        vertices = bundled.vertices.copy()
        vertices[poles, 0], vertices[poles, 1] = x, y
        grid = SphericalGrid(vertices, bundled.faces, order=15)
        basis, e1, e2 = grid.basis[poles], grid.e1[poles][:, None], grid.e2[poles][:, None]
        return grid.phi[poles], basis[..., :1] * e1 + basis[..., 1:] * e2

    _, vectors = at_poles(-0.0, -0.0)
    for x, y, expected in ((0.0, 0.0, 0.0), (0.0, 1e-300, np.pi / 2)):
        other_phi, other = at_poles(x, y)
        np.testing.assert_array_equal(other_phi, expected)
        np.testing.assert_allclose(other, vectors, rtol=0, atol=1e-12)

    for first, second in ((cosine, sine), (cosine + rotated, sine + rotated)):
        size = np.linalg.norm(vectors[:, first], axis=-1)
        assert size.min() > 0.3
        np.testing.assert_allclose(np.linalg.norm(vectors[:, second], axis=-1), size, rtol=2e-5)
        assert np.abs((vectors[:, first] * vectors[:, second]).sum(axis=-1)).max() < 1e-12


def test_the_pole_limit_changes_nothing_on_a_grid_clear_of_the_axis(ico4_grids):
    """ENCORE's grids are rotated off the axis, so their basis keeps every bit it had.

    Off the axis the phi-component is still the reference's expression,
    ``max(sin(theta), 1e-5)`` and all: the clamp never binds 0.023 from the
    axis, where the bundled grids' nearest vertex sits.
    """
    for grid in ico4_grids:
        theta, phi = grid.theta, grid.phi
        assert np.sin(theta).min() > AXIS_CLEARANCE
        clamped = np.maximum(np.sin(theta), 1e-5)
        for degree in (1, 2, 6, 15):
            gradient, _ = _harmonic_derivatives(degree, theta, phi)
            _, _, values = _legendre_derivatives(degree, theta)
            order = np.arange(degree + 1)[:, None]
            cosine_slots = np.concatenate([[0], np.arange(1, 2 * degree, 2)])
            sine_slots = np.arange(2, 2 * degree + 1, 2)
            sin_phi, cos_phi = np.sin(order * phi), np.cos(order * phi)
            np.testing.assert_array_equal(
                gradient[1, cosine_slots], values * -(order * sin_phi) / clamped
            )
            np.testing.assert_array_equal(
                gradient[1, sine_slots], values[1:] * (order[1:] * cos_phi[1:]) / clamped
            )


def test_a_grid_with_a_vertex_beside_the_axis_is_turned_clear_of_it():
    """Near the axis the ``(theta, phi)`` Jacobian is unreliable, not only on it.

    1e-5 rad from the axis the identity's comes out 0.74 on this mesh and a
    rigid rotation's, calibrated against it, 1.27. The check used to look
    only for vertices on the axis, ``sin(theta) < 1e-8``, and let such a grid
    through (third review); it now asks for the clearance that
    :func:`rotate_off_poles` guarantees, and the rotated grid passes.
    """
    vertices, faces = icosphere(2)
    n = 2 * vertices.shape[0]
    matrix = np.random.default_rng(3).random((n, n))
    matrix = matrix + matrix.T
    from sbci.alignment import pole_rotation

    for offset in (1e-5, 5e-4):
        near = SphericalGrid(vertices @ _rotation_about_y(offset).T, faces, order=2)
        assert near.pole_vertices(tolerance=1e-8).size == 0  # none on the axis itself
        assert near.pole_vertices().size == 2
        turned = align(
            [matrix, matrix], grids=(near, near), order=2, max_iterations=1, template_iterations=1
        )  # turned clear of the axis, and the turn recorded
        np.testing.assert_allclose(turned.grid_rotations[0], pole_rotation(near.vertices))

    clear = SphericalGrid(rotate_off_poles(vertices @ _rotation_about_y(1e-5).T), faces, order=2)
    assert clear.pole_vertices().size == 0
    result = align(
        [matrix, matrix], grids=(clear, clear), order=2, max_iterations=1, template_iterations=1
    )
    assert len(result.warps) == 2


def test_rotate_off_poles_clears_the_axis_as_the_grid_measures_it():
    """The clearance is ``sin(theta)`` on the unit sphere on both sides, whatever the radius.

    Measured on the raw coordinates, a sphere of radius 100 (FreeSurfer's)
    could not be rotated at all, and one of radius 0.5 was passed unrotated
    with its poles on the axis.
    """
    vertices, faces = icosphere(2)
    for radius in (1.0, 100.0, 0.5):
        grid = SphericalGrid(rotate_off_poles(radius * vertices), faces, order=1)
        assert grid.pole_vertices().size == 0
        assert np.sin(grid.theta).min() > AXIS_CLEARANCE
        np.testing.assert_array_equal(pole_rotation(radius * vertices), pole_rotation(vertices))


def test_the_jacobian_is_not_calibrated_against_a_vertex_beside_the_axis():
    """3e-6 rad from the axis the scheme's identity value is 0.03, which says nothing of the mesh.

    Divided out, it turned a rigid rotation's Jacobian there into 34 and 37
    (third review). Left alone, the two vertices read the scheme's own
    value, 0.945 on this coarse mesh, as the vertices on the axis always
    have; everywhere else the calibration is what it was.
    """
    vertices, faces = icosphere(2)
    grid = SphericalGrid(vertices @ _rotation_about_y(3e-6).T, faces, order=2)
    beside = np.flatnonzero(np.sin(grid.theta) < 1e-5)
    away = np.setdiff1d(np.arange(grid.n_vertices), beside)
    warp = SphericalWarp(grid, delta=1e-5)
    identity = warp._raw_jacobian()
    assert beside.size == 2 and identity[beside].max() < 0.5
    np.testing.assert_array_equal(warp._calibration[beside], 1.0)
    np.testing.assert_array_equal(warp._calibration[away], identity[away])

    turned = grid.vertices @ _rotation_about_y(np.radians(0.5)).T
    gamma = sphere_log_map(grid.vertices, turned)
    displacement = np.stack([(gamma * grid.e1).sum(axis=1), (gamma * grid.e2).sum(axis=1)], axis=1)
    jacobian = warp.compose(displacement).jacobian
    assert 0.9 < jacobian[beside].min() and jacobian[beside].max() < 1.1
    np.testing.assert_allclose(jacobian[away], 1.0, atol=1e-7)


def test_a_density_with_nothing_off_its_diagonal_is_refused(pair):
    """The diagonal is no part of a density, so a density with nothing else is empty.

    :meth:`Encore.root` zeroes the diagonal before it normalizes (second
    review), so such a density divided 0 by 0 and the template and costs
    came back NaN without a word, while :func:`align` checked the whole
    matrix for mass (third review).
    """
    grid, densities = pair
    n = 2 * grid.n_vertices
    diagonal = np.diag(np.linspace(1.0, 2.0, n))

    class _Connectome:  # anything with .dense(), as a ContinuousConnectome has
        def __init__(self, matrix):
            self.matrix = matrix

        def dense(self):
            return self.matrix

    encore = Encore(grid, grid)
    for empty in (diagonal, np.zeros((n, n))):
        with pytest.raises(ValueError, match="no mass off its diagonal"):
            encore.root(empty)
    with pytest.raises(ValueError, match="not finite"):
        encore.root(np.full((n, n), np.nan))
    for given in (diagonal, _Connectome(diagonal)):
        with pytest.raises(ValueError, match="connectome 1 has no mass off its diagonal"):
            align([densities[0], given], grids=(grid, grid), max_iterations=1)
    with pytest.raises(ValueError, match="template connectome has no mass off its diagonal"):
        align([densities[0]], template=_Connectome(diagonal), grids=(grid, grid), max_iterations=1)
    with pytest.raises(ValueError, match="not square"):
        align([np.ones(n), np.ones(n)], grids=(grid, grid))

    one_pair = diagonal.copy()
    one_pair[0, 1] = one_pair[1, 0] = 1.0  # a single connection off the diagonal is mass enough
    root = encore.root(one_pair)
    assert np.isfinite(root).all()
    assert (root**2 * encore.area_product).sum() == pytest.approx(1.0)


def test_a_coarse_grid_is_calibrated_however_far_its_identity_is_from_one():
    """On the 12-vertex icosahedron the scheme reads 0.46 for the identity: the mesh's chord error.

    Clear of the axis it is divided out like any other value, so the identity
    reads exactly 1. Until 6 October 2026 a value below one half was left
    alone (fourth review), and this grid's identity Jacobian read 0.46.
    """
    vertices, faces = icosphere(0)
    grid = SphericalGrid(vertices, faces, order=1)
    assert grid.n_vertices == 12 and np.sin(grid.theta).min() > AXIS_CLEARANCE
    warp = SphericalWarp(grid)
    assert warp._raw_jacobian().min() < 0.5
    np.testing.assert_allclose(warp._compute_jacobian(), 1.0, rtol=1e-12)


def test_a_density_stored_as_one_triangle_is_refused(pair):
    """The gradient reads each vertex's row; one triangle gives half the rows nothing.

    Accepted before, such a matrix silently never registered.
    """
    grid, densities = pair
    upper = np.triu(densities[1])
    with pytest.raises(ValueError, match="connectome 1 is not symmetric.*D \\+ D.T - diag"):
        align([densities[0], upper], grids=(grid, grid), max_iterations=1)
    symmetric = upper + upper.T - np.diag(np.diagonal(upper))
    align([densities[0], symmetric], grids=(grid, grid), max_iterations=1, template_iterations=1)


# --- the review of 11 October 2026 -------------------------------------------------


def test_grid_rotations_refuse_a_reflection_and_alignments_do_not_share_them():
    """A reflection was recorded as a grid rotation, and every Alignment shared one default."""
    vertices, faces = icosphere(2)
    grid = SphericalGrid(vertices, faces, order=2)
    density = np.ones((2 * grid.n_vertices,) * 2)
    with pytest.raises(ValueError, match="determinant"):
        align(
            [density, density],
            grids=(grid, grid),
            grid_rotations=(np.diag([1.0, 1.0, -1.0]), None),
        )
    first, second = Alignment(template=np.zeros(1)), Alignment(template=np.zeros(1))
    assert first.grid_rotations[0] is not second.grid_rotations[0]


def test_a_rotation_composed_onto_a_rotation_is_their_product_exactly():
    """Composing a step D onto a warp phi gives phi(exp_x(D(x))): R1 then R2 is R1 R2.

    The ray weights carry a rotation exactly, so two rigid turns compose to rounding and in
    the order the gradient assumes; the other order, R2 R1, puts vertices 0.03 away.
    """
    from scipy.spatial.transform import Rotation

    vertices, faces = icosphere(2)
    grid = SphericalGrid(rotate_off_poles(vertices), faces, order=2)
    base = grid.vertices

    def step(warp, rotation):
        tangent = sphere_log_map(base, base @ rotation.T)
        return np.stack([(tangent * warp._e1).sum(1), (tangent * warp._e2).sum(1)], axis=1)

    first = Rotation.from_rotvec([0.1, 0.2, 0.3]).as_matrix()
    second = Rotation.from_rotvec([-0.2, 0.1, 0.25]).as_matrix()
    warp = SphericalWarp(grid, delta=1e-5)
    warp = warp.compose(step(warp, first))
    np.testing.assert_allclose(warp.vertices, base @ first.T, rtol=0, atol=1e-12)
    warp = warp.compose(step(warp, second))
    np.testing.assert_allclose(warp.vertices, base @ (first @ second).T, rtol=0, atol=1e-12)
    assert np.abs(warp.vertices - base @ (second @ first).T).max() > 1e-2
    np.testing.assert_allclose(warp.jacobian, 1.0, rtol=0, atol=1e-5)


def test_align_refuses_a_template_that_is_not_a_unit_square_root_density(pair):
    """A nonzero diagonal, or a density where its root belongs, registered silently."""
    grid, densities = pair
    encore = Encore(grid, grid, delta=1e-5)
    root = encore.root(densities[0])
    on_diagonal = root + np.diag(np.full(root.shape[0], 0.01))
    on_diagonal /= np.sqrt((on_diagonal**2 * encore.area_product).sum())
    with pytest.raises(ValueError, match="nonzero diagonal"):
        align(densities[1:2], template=on_diagonal, grids=(grid, grid), max_iterations=1)
    with pytest.raises(ValueError, match="not a density"):
        align(densities[1:2], template=root**2, grids=(grid, grid), max_iterations=1)
    result = align(densities[1:2], template=root, grids=(grid, grid), max_iterations=1)
    assert len(result.warps) == 1


def test_a_step_is_composed_as_the_gradient_assumes():
    """The gradient is taken for phi(exp_x(D(x))); the reference applied the step after the warp.

    On this grid, after the 30-degree turn, the cost falls along a step at 0.79 of the rate
    the gradient predicts with the step applied after the warp, and at 0.99 composed as the
    gradient assumes (0.98 at the identity, either way; PORTING.md item 21).
    """
    from scipy.spatial.transform import Rotation

    vertices, faces = icosphere(3)
    grid = SphericalGrid(rotate_off_poles(vertices), faces, order=4)
    n = grid.n_vertices
    both = np.vstack([grid.vertices, grid.vertices])

    def bundles(ends):
        density = np.zeros((2 * n, 2 * n))
        for a, b in ends:
            ka = np.exp(6.0 * (both @ (np.asarray(a) / np.linalg.norm(a)) - 1))
            kb = np.exp(6.0 * (both @ (np.asarray(b) / np.linalg.norm(b)) - 1))
            density += np.outer(ka, kb) + np.outer(kb, ka)
        np.fill_diagonal(density, 0.0)
        return density

    fixed = bundles([([1, 0.2, 0.3], [0.1, 1, -0.5]), ([-0.3, 1, 0.2], [0.7, -0.6, 0.2])])
    moving = bundles([([1, 0.35, 0.2], [0.2, 1, -0.4]), ([-0.4, 1, 0.35], [0.75, -0.5, 0.3])])
    encore = Encore(grid, grid)
    target, source = encore.root(fixed), encore.root(moving)

    def cost(lh, rh):
        image = encore.concon.evaluate_root(source, lh, rh)
        return ((target - image) ** 2 * encore.area_product).sum(), image

    def rate(lh, rh):
        """The cost's fall along a step, over the fall the gradient predicts."""
        _, image = cost(lh, rh)
        descents = encore._descent(image, target - image)  # what register steps along
        predicted = -sum(g @ g for g in descents)
        steps = [(g[None, :, None] * grid.basis).sum(axis=1) for g in descents]
        eps = 2e-3 / max(np.linalg.norm(d, axis=1).max() for d in steps)
        ahead = cost(lh.compose(eps * steps[0]), rh.compose(eps * steps[1]))[0]
        behind = cost(lh.compose(-eps * steps[0]), rh.compose(-eps * steps[1]))[0]
        return (ahead - behind) / (2 * eps) / predicted

    turned = SphericalWarp(grid)
    turned.vertices = grid.vertices @ Rotation.from_rotvec([0.16, 0.26, 0.42]).as_matrix().T
    turned.jacobian = turned._compute_jacobian()
    assert 0.95 < rate(SphericalWarp(grid), SphericalWarp(grid)) < 1.05
    assert 0.95 < rate(turned, turned) < 1.05


# --- the descent register takes, the median, and what align refuses (PORTING.md item 24) --


def bundles(grid, ends, width=6.0):
    """A density of streamline bundles between the given directions, on both hemispheres."""
    both = np.vstack([grid.vertices, grid.vertices])
    density = np.zeros((both.shape[0], both.shape[0]))
    for a, b in ends:
        ka = np.exp(width * (both @ (np.asarray(a) / np.linalg.norm(a)) - 1))
        kb = np.exp(width * (both @ (np.asarray(b) / np.linalg.norm(b)) - 1))
        density += np.outer(ka, kb) + np.outer(kb, ka)
    np.fill_diagonal(density, 0.0)
    return density


def test_register_steps_down_the_cost(monkeypatch):
    """The first step register takes, against the cost's derivatives along every field.

    The rate test above steps along the gradient it is given; this one takes the step from
    register itself. Dropping the factor 2 of the derivatives' terms, swapping e1 and e2,
    dropping the e2 term or the divergence-free fields' gave cosines of 0.91, 0.23, 0.82
    and 0.70.
    """
    vertices, faces = icosphere(2)
    grid = SphericalGrid(rotate_off_poles(vertices), faces, order=3)
    fixed = bundles(grid, [([1, 0.2, 0.3], [0.1, 1, -0.5]), ([-0.3, 1, 0.2], [0.7, -0.6, 0.2])])
    moving = bundles(grid, [([1, 0.35, 0.2], [0.2, 1, -0.4]), ([-0.4, 1, 0.35], [0.75, -0.5, 0.3])])
    encore = Encore(grid, grid, max_iterations=1, backtracks=0)
    target, source = encore.root(fixed), encore.root(moving)
    taken, compose = [], SphericalWarp.compose
    monkeypatch.setattr(
        SphericalWarp, "compose", lambda self, d: taken.append(np.array(d)) or compose(self, d)
    )
    encore.register(target, moving, target_is_root=True)
    monkeypatch.setattr(SphericalWarp, "compose", compose)
    n, k = grid.n_vertices, grid.basis.shape[1]
    fields = grid.basis.transpose(0, 2, 1).reshape(2 * n, k)
    step = np.concatenate([np.linalg.lstsq(fields, d.ravel(), rcond=None)[0] for d in taken[:2]])

    def cost(lh, rh):
        image = encore.concon.evaluate_root(source, lh, rh)
        return ((target - image) ** 2 * encore.area_product).sum()

    identity = SphericalWarp(grid)
    slope = np.zeros(2 * k)
    for side in (0, 1):
        for j in range(k):
            ahead, behind = [identity, identity], [identity, identity]
            ahead[side] = identity.compose(1e-4 * grid.basis[:, j])
            behind[side] = identity.compose(-1e-4 * grid.basis[:, j])
            slope[side * k + j] = (cost(*ahead) - cost(*behind)) / 2e-4
    assert -(step @ slope) / np.linalg.norm(step) / np.linalg.norm(slope) > 0.98  # 0.997


def geodesic(encore, first, second):
    """The angle between two unit square-root densities in the area inner product."""
    inner = (first * second * encore.area_product).sum()
    return float(np.arccos(np.clip(inner, -1.0, 1.0)))


def test_the_template_takes_a_fifth_of_weiszfelds_step(grid):
    """From two alike of three subjects, a fifth of the way to the third.

    Weiszfeld's step weighs each subject by the inverse of its distance; the reference
    damps it to a fifth. Counting the subjects instead, a damping of 0.6, or the mean's
    step in place of the median's lands elsewhere. (Two subjects take no step since
    October 2026: their template is their midpoint.)
    """
    encore = Encore(grid, grid)
    first = bundles(grid, [([1, 0.2, 0.3], [0.1, 1, -0.5])])
    second = bundles(grid, [([1, 0.6, 0.1], [0.3, 1, -0.2])])
    roots = [encore.root(first), encore.root(second)]
    apart = geodesic(encore, *roots)
    assert 0.2 < apart < 1.0
    template = encore.template([first, first, second], iterations=1)
    to_each = sorted(geodesic(encore, template, root) for root in (roots[0], *roots))
    np.testing.assert_allclose(to_each, [0.2 * apart, 0.2 * apart, 0.8 * apart], rtol=1e-6)


def test_the_template_of_two_subjects_is_their_midpoint_in_either_order(grid):
    """Every point between two subjects is a median; the steps ended a fifth of the way.

    That from whichever subject rounding put nearer their mean, so the order the two
    were listed in, or the machine, chose the template. It is their normalized sum now,
    the same bits in either order and as far from each.
    """
    encore = Encore(grid, grid)
    first = bundles(grid, [([1, 0.2, 0.3], [0.1, 1, -0.5])])
    second = bundles(grid, [([1, 0.6, 0.1], [0.3, 1, -0.2])])
    roots = [encore.root(first), encore.root(second)]
    template = encore.template([first, second])
    np.testing.assert_array_equal(encore.template([second, first], iterations=0), template)
    to_each = [geodesic(encore, template, root) for root in roots]
    np.testing.assert_allclose(to_each, 0.5 * geodesic(encore, *roots), rtol=1e-9)
    assert (template**2 * encore.area_product).sum() == pytest.approx(1.0, abs=1e-12)
    result = align([second, first], grids=(grid, grid), max_iterations=0)
    np.testing.assert_array_equal(result.template, template)


def test_three_subjects_take_weiszfelds_steps_as_before():
    """The start nearest the mean and one damped step, as the template has always taken them."""
    grid, densities = six_subjects(5)
    encore = Encore(grid, grid)
    roots = [encore.root(d) for d in densities[:3]]
    start = encore.template(densities[:3], iterations=0)
    gaps = [((r - sum(roots) / 3) ** 2 * encore.area_product).sum() for r in roots]
    np.testing.assert_array_equal(start, roots[int(np.argmin(gaps))])
    directions, weights = np.zeros_like(start), 0.0
    for root in roots:
        inner = (root * start * encore.area_product).sum()
        if 1 - abs(inner) >= 1e-14:  # the start itself is no direction
            distance = np.arccos(inner)
            directions += (root - np.cos(distance) * start) / np.sin(distance)
            weights += 1 / distance
    mean = directions / weights
    size = np.sqrt((mean**2 * encore.area_product).sum())
    expected = np.cos(0.2 * size) * start + np.sin(0.2 * size) * mean / size
    expected /= np.sqrt((expected**2 * encore.area_product).sum())
    np.testing.assert_allclose(encore.template(densities[:3], iterations=1), expected, atol=1e-14)


def test_the_template_is_a_median_and_stays_with_the_many(grid):
    """Four subjects alike and one apart: the median stays with the four, the mean would not.

    The Karcher mean sits about a fifth of the way to the fifth subject; the median ends a
    hundredth of the way out.
    """
    encore = Encore(grid, grid)
    many = bundles(grid, [([1, 0.2, 0.3], [0.1, 1, -0.5])])
    apart = bundles(grid, [([1, 0.6, 0.1], [0.3, 1, -0.2])])
    template = encore.template([many, many, many, many, apart], iterations=100)
    distance = geodesic(encore, encore.root(many), encore.root(apart))
    assert geodesic(encore, template, encore.root(many)) < 0.05 * distance


def test_align_refuses_a_template_array_that_is_negative_or_in_one_triangle(pair):
    grid, densities = pair
    encore = Encore(grid, grid, delta=1e-5)
    root = encore.root(densities[0])
    upper = np.triu(root)
    upper /= np.sqrt((upper**2 * encore.area_product).sum())
    for template, match in ((-root, "nonnegative"), (upper, "not symmetric")):
        with pytest.raises(ValueError, match=match):
            align(densities[1:2], template=template, grids=(grid, grid), max_iterations=1)


def test_a_grid_turned_by_hand_that_needs_another_turn_maps_back_to_its_file(grid):
    """The turn align makes is recorded after the one given: T R, not R T (9 degrees off)."""
    from scipy.spatial.transform import Rotation

    vertices, faces = icosphere(2)
    by_hand = Rotation.align_vectors([[0, 0, 1]], [vertices[5]])[0].as_matrix()
    turned = SphericalGrid(vertices @ by_hand.T, faces, order=1)
    assert turned.pole_vertices().size  # vertex 5 is now on the axis
    n = 2 * turned.n_vertices
    density = np.random.default_rng(0).random((n, n))
    density += density.T
    result = align(
        [density, density],
        grids=(turned, turned),
        grid_rotations=(by_hand, by_hand),
        max_iterations=0,
        template_iterations=0,
    )
    warp = result.warps[0]  # the identity: back in the file's frame, the file's vertices
    file_vertices = vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
    np.testing.assert_allclose(warp.lh_vertices @ warp.lh_rotation, file_vertices, atol=1e-12)


def test_a_grid_no_turn_clears_of_the_axis_is_refused():
    """pole_rotation's RuntimeError escaped where the documents promise a refusal."""
    from scipy.spatial import ConvexHull

    vertices, _ = icosphere(2)
    vertices = vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
    # for each of pole_rotation's five turns, a vertex the turn sends to the north pole
    caught = []
    for angle in (0.0, 0.3, 0.7, 1.1, 1.7):
        c, s = np.cos(angle), np.sin(angle)
        caught.append(np.array([0.0, 0.0, 1.0]) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]))
    points = np.vstack([vertices, caught])
    points = points[np.unique(np.round(points, 12), axis=0, return_index=True)[1]]
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    # outward, as the warp's fold test expects
    centres = points[faces].mean(axis=1)
    normals = np.cross(
        points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]
    )
    inward = (normals * centres).sum(axis=1) < 0
    faces[inward] = faces[inward][:, ::-1]
    trapped = SphericalGrid(points, faces, order=1)
    n = 2 * trapped.n_vertices
    density = np.random.default_rng(0).random((n, n))
    density += density.T
    with pytest.raises(ValueError, match="no turn pole_rotation tries clears"):
        align([density, density], grids=(trapped, trapped), max_iterations=1)


@pytest.mark.parametrize(
    "setting",
    [
        {"step": 0.0},
        {"step": -0.05},
        {"step": np.nan},
        {"max_iterations": -3},
        {"max_iterations": 2.5},
        {"threshold": -1.0},
        {"threshold": np.nan},
        {"threshold": np.inf},
        {"backtracks": -1},
        {"delta": 0.0},
        {"delta": np.nan},
        {"template_iterations": -1},
        {"step": "0.1"},
        {"step": True},
        {"threshold": True},
        {"threshold": "1e-8"},
        {"delta": "1e-5"},
        {"delta": np.True_},
    ],
)
def test_settings_that_cannot_register_are_refused(pair, setting):
    """Each returned unmoved warps, or took every step whatever it did, without a word.

    A string passed float() and failed later in a ufunc, or as delta was repeated by
    ``2 * delta``; True was a step of 1.0, and a threshold of 1.0 accepted no step.
    """
    grid, densities = pair
    (name,) = setting
    with pytest.raises(ValueError, match=name):
        align(densities, grids=(grid, grid), **setting)


def test_the_settings_are_held_as_floats(grid):
    encore = Encore(grid, grid, step=1, threshold=np.float32(0.5), delta=np.float64(1e-5))
    assert [type(value) for value in (encore.step, encore.threshold, encore.delta)] == [float] * 3
    assert encore.concon.step == 2e-5


def test_a_basis_of_order_zero_is_refused(sphere):
    """It holds no tangent field at all, so nothing registered on it could move."""
    with pytest.raises(ValueError, match="order"):
        SphericalGrid(*sphere, order=0)


def test_a_basis_above_order_85_is_refused(sphere):
    """At 86 factorial(171) and SciPy's lpmv overflow, the basis was NaN, and no step was taken."""
    for order in (86, 120):
        with pytest.raises(ValueError, match="at most 85"):
            SphericalGrid(*sphere, order=order)
    grid = SphericalGrid(*sphere, order=85)
    assert np.isfinite(grid.basis).all() and np.isfinite(grid.laplacian).all()


def test_the_default_template_runs_until_its_steps_are_short():
    """Ten steps, the reference's, stopped the median short: here 0.16 rad from where it ends.

    By default the template takes up to a hundred, and the rule that a step below 0.005
    ends it stops it first, after 36 here; ConSEAL's template does the same (PORTING.md
    item 25).
    """
    vertices, faces = icosphere(2)
    grid = SphericalGrid(rotate_off_poles(vertices), faces, order=2)
    rng = np.random.default_rng(5)
    densities = [
        bundles(grid, [(rng.normal(size=3), rng.normal(size=3)) for _ in range(3)], width=4.0)
        for _ in range(6)
    ]
    encore = Encore(grid, grid)
    converged = encore.template(densities, iterations=1000)  # the rule stops it first
    np.testing.assert_array_equal(encore.template(densities), converged)
    result = align(densities, grids=(grid, grid), max_iterations=0)
    np.testing.assert_array_equal(result.template, converged)
    assert geodesic(encore, encore.template(densities, iterations=10), converged) > 0.15


# --- the fourth review of 12 October 2026 (PORTING.md item 27) --------------------------


def six_subjects(seed):
    """Six subjects of three bundles each, on a level-2 icosphere clear of the axis."""
    vertices, faces = icosphere(2)
    grid = SphericalGrid(rotate_off_poles(vertices), faces, order=2)
    rng = np.random.default_rng(seed)
    densities = [
        bundles(grid, [(rng.normal(size=3), rng.normal(size=3)) for _ in range(3)], width=4.0)
        for _ in range(6)
    ]
    return grid, densities


def test_the_template_starts_from_the_subject_nearest_the_mean():
    """Here the last; with the last left out of the mean, the fourth would be.

    Nothing pinned the start: from the first subject, the farthest, or a mean that
    missed the last subject, the template passed every test.
    """
    grid, densities = six_subjects(6)
    encore = Encore(grid, grid)
    roots = np.stack([encore.root(d) for d in densities])
    gaps = [((r - roots.mean(axis=0)) ** 2 * encore.area_product).sum() for r in roots]
    nearest = int(np.argmin(gaps))
    assert nearest not in (0, int(np.argmax(gaps)))
    short = [((r - roots[:-1].mean(axis=0)) ** 2 * encore.area_product).sum() for r in roots]
    assert nearest != int(np.argmin(short))
    np.testing.assert_array_equal(encore.template(densities, iterations=0), roots[nearest])
    result = align(densities, grids=(grid, grid), max_iterations=0, template_iterations=0)
    np.testing.assert_array_equal(result.template, roots[nearest])


def test_the_rule_ends_the_template_at_the_first_step_shorter_than_five_thousandths():
    """The 36th step on test_the_default_template_runs_until_its_steps_are_short's six.

    A rule at 0.002 or at 0.01 passed every test.
    """
    grid, densities = six_subjects(5)
    encore = Encore(grid, grid)
    converged = encore.template(densities, iterations=1000)
    np.testing.assert_array_equal(encore.template(densities, iterations=36), converged)
    assert not np.array_equal(encore.template(densities, iterations=35), converged)


def _median_by_full_steps(encore, densities, iterations=3000):
    """The median by full Weiszfeld steps from the roots' mean, apart from Encore.template."""
    area = encore.area_product
    roots = [encore.root(d) for d in densities]
    median = sum(roots) / len(roots)
    median = median / np.sqrt((median**2 * area).sum())
    for _ in range(iterations):
        directions, weight = np.zeros_like(median), 0.0
        for root in roots:
            angle = float(np.arccos(np.clip((root * median * area).sum(), -1.0, 1.0)))
            if angle < 1e-12:
                continue
            directions += (root - np.cos(angle) * median) / np.sin(angle)
            weight += 1.0 / angle
        step = directions / weight
        size = float(np.sqrt((step**2 * area).sum()))
        if size < 1e-13:
            break
        median = np.cos(size) * median + np.sin(size) * step / size
        median = median / np.sqrt((median**2 * area).sum())
    return median


def test_the_templates_stopping_length_is_a_setting():
    """template_tolerance ends the Weiszfeld steps, 0.005 by default (A3-03).

    The rule is absolute. These six sit 0.47 to 0.90 rad from their median, found apart by
    full Weiszfeld steps; the default ends the template 0.0072 rad from it, the 36th step
    above, and 0.0005 ends it 0.0007 rad away. Nothing set the length before.
    """
    grid, densities = six_subjects(5)
    encore = Encore(grid, grid)
    median = _median_by_full_steps(encore, densities)
    default = encore.template(densities)
    np.testing.assert_array_equal(default, encore.template(densities, tolerance=TEMPLATE_TOLERANCE))
    tight = encore.template(densities, iterations=1000, tolerance=0.0005)
    assert geodesic(encore, tight, median) < 0.2 * geodesic(encore, default, median)
    assert geodesic(encore, tight, median) < 0.002
    result = align(
        densities,
        grids=(grid, grid),
        max_iterations=0,
        template_iterations=1000,
        template_tolerance=0.0005,
    )
    np.testing.assert_array_equal(result.template, tight)


@pytest.mark.parametrize("tolerance", [-0.001, np.nan, np.inf, "0.005", True])
def test_a_stopping_length_that_is_no_length_is_refused(pair, tolerance):
    """A negative or infinite length, NaN, a string or a bool cannot end the steps."""
    grid, densities = pair
    with pytest.raises(ValueError, match="tolerance"):
        Encore(grid, grid).template(densities, tolerance=tolerance)
    with pytest.raises(ValueError, match="template_tolerance"):
        align(densities, grids=(grid, grid), max_iterations=0, template_tolerance=tolerance)


def test_a_halved_step_is_doubled_back_after_it_is_accepted(monkeypatch):
    """PORTING.md item 4: halved while it fails, doubled again once one is accepted.

    The trial lengths here run 1, 0.5, 0.25 (accepted), then 0.5; a step kept at its
    halved length, or reset to the full one, passed every test.
    """
    vertices, faces = icosphere(2)
    grid = SphericalGrid(rotate_off_poles(vertices), faces, order=3)
    fixed = bundles(grid, [([1, 0.2, 0.3], [0.1, 1, -0.5]), ([-0.3, 1, 0.2], [0.7, -0.6, 0.2])])
    moving = bundles(grid, [([1, 0.35, 0.2], [0.2, 1, -0.4]), ([-0.4, 1, 0.35], [0.75, -0.5, 0.3])])
    encore = Encore(grid, grid, step=1.0, max_iterations=4, backtracks=6)
    n, k = grid.n_vertices, grid.basis.shape[1]
    fields = grid.basis.transpose(0, 2, 1).reshape(2 * n, k)
    lengths, compose = [], SphericalWarp.compose

    def measured(self, displacement):
        if self.grid is grid:
            coefficients = np.linalg.lstsq(fields, np.ravel(displacement), rcond=None)[0]
            lengths.append(np.linalg.norm(coefficients))
        return compose(self, displacement)

    accepted = []
    monkeypatch.setattr(SphericalWarp, "compose", measured)
    encore.register(fixed, moving, callback=lambda i, c: accepted.append(len(lengths)))
    left = np.round(np.array(lengths[::2]), 6)  # each trial composes the left, then the right
    for at in (count // 2 - 1 for count in accepted):  # the left trial each acceptance took
        if left[at] < 0.5 and at + 1 < left.size:
            assert left[at + 1] == pytest.approx(2 * left[at]), left.tolist()
            return
    pytest.fail(f"no step was accepted below half its length: {left.tolist()}")


def test_align_takes_a_template_of_unit_mass_and_no_other(pair):
    """Its tolerance was unpinned: the one test passed a density, mass far from 1."""
    grid, densities = pair
    root = Encore(grid, grid).root(densities[0])
    for mass in (0.5, 1 + 1e-5):
        with pytest.raises(ValueError, match="mass"):
            align(densities, template=root * np.sqrt(mass), grids=(grid, grid), max_iterations=0)
    align(densities, template=root * np.sqrt(1 + 1e-9), grids=(grid, grid), max_iterations=0)


def capped_sphere():
    """A sphere meshed finely except over a 35-degree cap about +z, where twelve vertices sit.

    The convex hull of 3,000 random points outside the cap and a dozen inside, with
    points 20 to 35 degrees from +z to locate, and the vertices within 45 degrees of it:
    big flat faces beside small ones.
    """
    from scipy.spatial import ConvexHull

    rng = np.random.default_rng(4)
    points = normalize_rows(rng.normal(size=(20000, 3)))
    outside = points[points[:, 2] < np.cos(np.radians(35))][:3000]
    cap = normalize_rows(np.c_[0.35 * rng.normal(size=(12, 2)), np.ones(12)])
    vertices = np.vstack([outside, cap])
    faces = ConvexHull(vertices).simplices.copy()
    a, b, c = (vertices[faces[:, corner]] for corner in range(3))
    inward = (np.cross(b - a, c - a) * (a + b + c)).sum(axis=1) < 0
    faces[inward] = faces[inward][:, ::-1]
    theta = np.radians(rng.uniform(20, 35, size=4000))
    phi = rng.uniform(0, 2 * np.pi, size=4000)
    probes = np.c_[np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    near = vertices[vertices[:, 2] > np.cos(np.radians(45))]  # where faces tie
    return vertices, faces, np.vstack([probes[:1500], near])


def closest_faces_near_the_cap(vertices, faces, points):
    """Every point's closest face by testing every face with a corner within 60 degrees of +z.

    The points lie within 45 degrees of it and a hair from the mesh, so no other face can
    be the closest; those faces, in their own order, break a tie as the whole mesh does.
    """
    kept = np.flatnonzero((vertices[faces][:, :, 2] > np.cos(np.radians(60))).any(axis=1))
    return kept[MeshQuery(vertices, faces[kept])._exact_faces(points)]


def test_the_point_search_is_exact_on_an_irregular_mesh():
    """Of 4,000 such points, 130 got a face 0.069 away where one lay 0.025 away.

    The best of the twelve candidates lay within four sagittas, so it was kept. Now it
    is kept only where no face outside the twelve can be as near.
    """
    vertices, faces, points = capped_sphere()
    _, _, chosen = MeshQuery(vertices, faces).query_faces(points)
    np.testing.assert_array_equal(chosen, closest_faces_near_the_cap(vertices, faces, points))


def test_no_point_of_the_bundled_grids_needs_the_search_of_every_face(monkeypatch):
    """The narrowed search settles every point there, so it stays as fast as before."""
    from sbci.alignment import _hemisphere_grids

    asked = []
    exact = MeshQuery._exact_faces
    monkeypatch.setattr(
        MeshQuery,
        "_exact_faces",
        lambda self, points: asked.append(len(points)) or exact(self, points),
    )
    points = normalize_rows(np.random.default_rng(0).normal(size=(20000, 3)))
    for rotate in (True, False):  # ENCORE's grids and ConSEAL's
        for grid in _hemisphere_grids(1, rotate=rotate):
            MeshQuery(grid.vertices, grid.faces).query_faces(np.vstack([points, grid.vertices]))
    assert not asked


def test_a_template_takes_densities_of_the_grids_shape_and_at_least_one(grid):
    """A row or a column broadcast against the areas and made a template; [] an IndexError."""
    encore = Encore(grid, grid)
    n = 2 * grid.n_vertices
    full = bundles(grid, [([1, 0.2, 0.3], [0.1, 1, -0.5])])
    for odd in (full[:1], full[:, :1]):
        with pytest.raises(ValueError, match=f"{n} x {n}"):
            encore.template([full, odd, full])
    for empty in ([], iter([])):
        with pytest.raises(ValueError, match="at least one density"):
            encore.template(empty)


@pytest.mark.parametrize("iterations", [-1, 2.5, np.nan])
def test_the_template_refuses_a_count_of_steps_that_is_not_one(pair, iterations):
    """-1 returned the starting subject, 2.5 took two steps."""
    grid, densities = pair
    with pytest.raises(ValueError, match="iterations"):
        Encore(grid, grid).template(densities, iterations)


@pytest.mark.parametrize("iterations", [10.0, np.float64(3), np.int64(2)])
def test_a_whole_number_of_template_steps_is_taken_in_any_type(pair, iterations):
    """10.0 passed align's check, then stopped range() with a TypeError."""
    grid, densities = pair
    result = align(densities, grids=(grid, grid), max_iterations=0, template_iterations=iterations)
    expected = Encore(grid, grid).template(densities, int(iterations))
    np.testing.assert_array_equal(result.template, expected)


def test_a_basis_order_written_as_a_float_is_its_whole_number(sphere):
    """order=2.0 passed the check and then failed in the basis."""
    np.testing.assert_array_equal(
        SphericalGrid(*sphere, order=2.0).basis, SphericalGrid(*sphere, order=2).basis
    )


def test_a_generator_of_densities_is_read_one_at_a_time():
    """Listed first, eight subjects held eight densities beside their eight roots."""
    import tracemalloc

    grid, densities = six_subjects(5)
    densities += densities[:2]
    size = densities[0].nbytes

    def peak(count):
        tracemalloc.start()
        Encore(grid, grid).template((d.copy() for d in densities[:count]), iterations=1)
        _, top = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return top

    # seven more roots, and a density or two in hand while each is read: listed, seven more
    assert peak(8) - peak(1) < 7 * size + 4 * size


def test_align_refuses_the_gpu_before_it_builds_anything(pair, monkeypatch):
    """Without CuPy, device="gpu" is refused at once, not after the grids are built."""
    import sbci.alignment as alignment

    def missing():
        raise ImportError("no CuPy here")

    def built(*args, **kwargs):
        raise AssertionError("the grids were built first")

    monkeypatch.setattr(alignment._device, "cupy", missing)
    monkeypatch.setattr(alignment, "_hemisphere_grids", built)
    _, densities = pair
    with pytest.raises(ImportError, match="no CuPy here"):
        align(densities, device="gpu")


def test_a_template_in_single_precision_is_taken_at_its_precision(pair):
    """Normalized in float32, a template's mass is 1 only within about 1e-6; it was refused."""
    grid, densities = pair
    root = Encore(grid, grid).root(densities[0])
    single = (root * np.sqrt(1 + 3e-6)).astype(np.float32)
    taken = align(densities, template=single, grids=(grid, grid), max_iterations=2)
    exact = align(densities, template=root, grids=(grid, grid), max_iterations=2)
    # float32's rounding moves a registration as an input one unit in its last place does,
    # by up to 1e-4 of its cost after a few steps (tests/reference/gpu_probe.py spread)
    np.testing.assert_allclose(taken.costs, exact.costs, rtol=1e-3, atol=1e-12)
    with pytest.raises(ValueError, match="mass"):
        align(densities, template=root * np.sqrt(1 + 3e-6), grids=(grid, grid), max_iterations=0)


# --- the GPU's review of 13 October 2026 (PORTING.md item 28) ---------------------------


def test_a_search_of_every_face_keeps_to_its_budget_however_many_faces(monkeypatch):
    """Its passes were 256 points by every face: on 81,920 faces, temporaries of 10 GB.

    Each pass of either search of more faces than the candidates -- every face, and the
    faces near enough to an unsettled point -- now takes at most ``_PAIRS_PER_PASS`` pairs,
    one point's at least, and finds what one pass would.
    """
    import sbci.alignment as alignment

    vertices, faces, located = capped_sphere()
    query = MeshQuery(vertices, faces)
    inside = 0.5 * located[:40]  # far off the mesh: every face is searched
    expected = query._exact_faces(np.vstack([located, inside]))
    widest = []
    closest = alignment._closest_on_triangles

    def watched(p, a, b, c, xp=np):
        widest.append(int(np.prod(np.broadcast_shapes(np.shape(p), np.shape(a))[:-1])))
        return closest(p, a, b, c, xp)

    monkeypatch.setattr(alignment, "_PAIRS_PER_PASS", 2000)
    monkeypatch.setattr(alignment, "_closest_on_triangles", watched)
    _, _, found = MeshQuery(vertices, faces).query_faces(np.vstack([located, inside]))
    passes = widest[1:]  # the first is the narrowed search, twelve candidates a point
    assert len(passes) > 2 and max(passes) <= max(2000, faces.shape[0])
    np.testing.assert_array_equal(found, expected)


def small_irregular_mesh(seed):
    """The hull of 40 to 400 points drawn denser toward an axis, and points 0.3 to 1.6 out.

    Faces large and small side by side, and points inside the sphere and outside it: on
    the capped sphere nearly every point went on to the faces near it, so the rule that
    keeps a best candidate was hardly asked, and one that kept more passed there.
    """
    from scipy.spatial import ConvexHull

    rng = np.random.default_rng(seed)
    count = int(rng.integers(40, 400))
    sharpness = rng.uniform(0, 12)
    axis = normalize_rows(rng.normal(size=(1, 3)))[0]
    kept = []
    while sum(len(k) for k in kept) < count:
        points = normalize_rows(rng.normal(size=(4000, 3)))
        kept.append(points[rng.random(len(points)) < np.exp(sharpness * (points @ axis - 1))])
    vertices = np.vstack(kept)[:count]
    faces = ConvexHull(vertices).simplices.copy()
    a, b, c = (vertices[faces[:, corner]] for corner in range(3))
    inward = (np.cross(b - a, c - a) * (a + b + c)).sum(axis=1) < 0
    faces[inward] = faces[inward][:, ::-1]
    points = normalize_rows(rng.normal(size=(3000, 3))) * rng.uniform(0.3, 1.6, size=(3000, 1))
    return vertices, faces, points


@pytest.mark.parametrize("seed", [0, 3, 26, 44])
def test_a_best_candidate_is_kept_only_where_no_other_face_can_beat_it(monkeypatch, seed):
    """Every point's face is the closest, the candidates' best kept or not.

    Kept without the reach of a face from its centroid, or with half of it, 2 to 78 points
    of the 3,000 got a farther face.
    """
    sent = []
    nearest = MeshQuery._nearest_faces
    monkeypatch.setattr(
        MeshQuery,
        "_nearest_faces",
        lambda self, points, gap: sent.append(len(points)) or nearest(self, points, gap),
    )
    vertices, faces, points = small_irregular_mesh(seed)
    query = MeshQuery(vertices, faces)
    _, _, face = query.query_faces(points)
    assert sum(sent) < len(points)  # the candidates settled some
    np.testing.assert_array_equal(face, query._exact_faces(points))


# --- the review of 20 October 2026 (PORTING.md item 38) ---------------------------------


def test_the_threads_are_capped_by_sbci_threads_or_else_omp_num_threads(monkeypatch, grid):
    """Only the CPU affinity counted: a two-core job with OMP_NUM_THREADS=1 started two threads."""
    import os

    import sbci.alignment as alignment

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    monkeypatch.delenv("SBCI_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert alignment._thread_count() == 8
    for value, expected in (("1", 1), ("3", 3), ("4,2", 4), ("32", 8), ("many", 8), ("0", 8)):
        monkeypatch.setenv("OMP_NUM_THREADS", value)  # one that names no count is ignored
        assert alignment._thread_count() == expected, value
    monkeypatch.setenv("SBCI_THREADS", "6")
    assert alignment._thread_count() == 6  # over OMP_NUM_THREADS=0, and over 1 as well
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    assert alignment._thread_count() == 6
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)
    assert alignment._thread_count() == 2  # a cap on the cores, not more than them
    for bad in ("0", "two", "2.5", "-1"):
        monkeypatch.setenv("SBCI_THREADS", bad)
        with pytest.raises(ValueError, match="SBCI_THREADS must be a whole number"):
            alignment._thread_count()

    monkeypatch.delenv("SBCI_THREADS")
    started, pool = [], alignment.ThreadPoolExecutor
    monkeypatch.setattr(alignment, "ThreadPoolExecutor", lambda n: started.append(n) or pool(n))
    points = normalize_rows(np.random.default_rng(2).normal(size=(1000, 3)))
    query = MeshQuery(grid.vertices, grid.faces, block=64)
    found = query.query_faces(points)  # OMP_NUM_THREADS=1: the blocks one after another
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    again = query.query_faces(points)
    assert started == [2]
    assert all(np.array_equal(a, b) for a, b in zip(found, again, strict=True))


def test_a_displacement_is_one_pair_of_components_a_vertex(grid):
    """An (n, 3) displacement lost its third column, and one row moved every vertex alike."""
    warp = SphericalWarp(grid, delta=1e-5)
    n = grid.n_vertices
    for shape in ((n, 3), (1, 2), (n - 1, 2), (2 * n,)):
        with pytest.raises(ValueError, match=rf"\({n}, 2\) here; got \({shape[0]}"):
            warp.compose(np.zeros(shape))
    np.testing.assert_allclose(warp.compose(np.zeros((n, 2))).vertices, grid.vertices, atol=1e-12)


def test_a_template_named_by_a_string_is_refused(pair):
    """NumPy's float() of the string failed, and said nothing of what template= takes."""
    grid, densities = pair
    for name in ("median", "mean", b"median"):
        with pytest.raises(ValueError, match="template=None, the default, estimates"):
            align(densities, template=name, grids=(grid, grid), max_iterations=0)


def test_evaluate_gives_none_of_the_mass_moved_onto_the_diagonal_back():
    """As ``Concon.m``'s evaluate: the diagonal is zeroed after the transport and not restored.

    A density concentrated near the diagonal, as a structural connectome is, has mass
    interpolated onto the diagonal by any warp that moves a vertex off a vertex: here 1.7%
    of it, of the 2.0% the aligned density loses (the transport itself the other 0.3%, on
    so coarse a mesh). The test pins the reference's arithmetic; a restored mass fails it.
    """
    from sbci.alignment import interpolate_product

    vertices, faces = icosphere(2)
    grid = SphericalGrid(rotate_off_poles(vertices), faces, order=2)
    points = np.vstack([grid.vertices, grid.vertices])
    distance = np.arccos(np.clip(points @ points.T, -1.0, 1.0))
    local = np.exp(-(distance**2) / (2 * 0.25**2))
    np.fill_diagonal(local, 0.0)
    displacement = 0.05 * np.stack([np.sin(3 * grid.theta), np.cos(2 * grid.phi)], axis=1)
    warp = SphericalWarp(grid, delta=1e-5).compose(displacement)
    concon = Concon(grid, grid, delta=1e-5)
    evaluated = concon.evaluate(local, warp, warp)

    coordinates = concon._coordinates(warp.vertices, warp.vertices)
    jacobian = np.concatenate([warp.jacobian, warp.jacobian])
    kept = interpolate_product(coordinates, coordinates, local) * np.outer(jacobian, jacobian)
    kept = np.maximum((kept + kept.T) / 2, 0)  # the transport, its diagonal kept
    off = ~np.eye(local.shape[0], dtype=bool)
    np.testing.assert_array_equal(evaluated[off], kept[off])  # no rescaling of the rest
    assert not np.diagonal(evaluated).any()
    mass = (local * concon.area_product).sum()
    on_diagonal = (np.diagonal(kept) * concon.areas**2).sum() / mass
    lost = 1 - (evaluated * concon.area_product).sum() / mass
    assert 0.01 < on_diagonal < 0.03 and on_diagonal > 0.8 * lost


# --- the review of 23 November 2026, A3-06 ---------------------------------------------


def test_each_subjects_root_is_taken_once_to_register_it(monkeypatch):
    """The first cost of a trace is the registration's own, from the root it computes.

    align took a second root of every subject for that first cost, a density-sized
    computation each.
    """
    grid, densities = six_subjects(5)
    encore = Encore(grid, grid)
    template = encore.template(densities)
    calls = []
    original = Encore._root

    def counted(self, density):
        calls.append(density.shape)
        return original(self, density)

    monkeypatch.setattr(Encore, "_root", counted)
    result = align(densities, template=template, grids=(grid, grid), max_iterations=2)
    assert len(calls) == len(densities)
    monkeypatch.undo()
    for density, trace in zip(densities, result.traces, strict=True):
        assert trace[0] == ((template - encore.root(density)) ** 2 * encore.area_product).sum()


def test_connectomes_are_held_at_their_stored_precision(sc_metadata):
    """A connectome's float32 matrix is held as it is, not copied to float64 at the start.

    Every step that computes with it takes its own float64 copy, which holds float32
    values exactly, so the connectomes align as their float64 matrices do, bit for bit;
    a float64 copy of every subject, made at the start, held twice the memory.
    """
    import tracemalloc

    from sbci.connectome import ContinuousConnectome
    from sbci.grid import to_condensed

    grid, densities = six_subjects(5)
    n = 2 * grid.n_vertices
    area = np.concatenate([grid.areas, grid.areas])
    connectomes, matrices = [], []
    for density in densities + densities[:2]:
        connectome = ContinuousConnectome(
            data=to_condensed(density / (area @ density @ area)).astype(np.float32),
            area=area,
            mask=np.ones(n, dtype=bool),
            metadata=sc_metadata,
        )
        connectomes.append(connectome)
        matrices.append(connectome.dense().astype(np.float64))
    template = Encore(grid, grid).template(matrices[:4])
    peaks, results = [], []
    for given in (matrices, connectomes):
        tracemalloc.start()
        results.append(align(given, template=template, grids=(grid, grid), max_iterations=1))
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    for a, b in zip(results[0].warps, results[1].warps, strict=True):
        np.testing.assert_array_equal(a.lh_vertices, b.lh_vertices)
        np.testing.assert_array_equal(a.rh_jacobian, b.rh_jacobian)
    np.testing.assert_array_equal(results[0].costs, results[1].costs)
    np.testing.assert_array_equal(np.stack(results[0].aligned), np.stack(results[1].aligned))
    # the float64 matrices were made before; the connectomes' are made inside align, at half
    # their float64 size each (a float64 copy of each would be one each, and more besides)
    held = (peaks[1] - peaks[0]) / (len(connectomes) * n * n * 8)
    assert held < 0.75, held
