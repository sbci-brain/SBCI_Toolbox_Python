"""Structure-function coupling.

Checked against closed forms where the answer is writable by hand, and against
the behaviours the reference depends on: constant profiles become NaN rather
than zero, small regions are suppressed, and the discrete form centres its
vectors while the other two do not.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from sbci.coupling import (
    MIN_AREA,
    discrete_coupling,
    global_coupling,
    local_coupling,
    structure_function_coupling,
)

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
from reference_coupling import discrete_as_the_reference  # noqa: E402


@pytest.fixture
def symmetric():
    """A small symmetric matrix with a zero diagonal."""
    return np.array(
        [
            [0.0, 1.0, 2.0, 3.0],
            [1.0, 0.0, 4.0, 5.0],
            [2.0, 4.0, 0.0, 6.0],
            [3.0, 5.0, 6.0, 0.0],
        ]
    )


# --- global ----------------------------------------------------------------


def test_identical_matrices_couple_perfectly(symmetric):
    """Cosine similarity of a vector with itself is exactly one."""
    np.testing.assert_allclose(global_coupling(symmetric, symmetric), 1.0)


def test_scaling_does_not_change_cosine_similarity(symmetric):
    """A cosine compares direction, so FC scaled by any positive factor agrees."""
    np.testing.assert_allclose(global_coupling(symmetric, 7.5 * symmetric), 1.0)


def test_negated_fc_gives_minus_one(symmetric):
    np.testing.assert_allclose(global_coupling(symmetric, -symmetric), -1.0)


def test_global_matches_a_hand_computed_row():
    """One row worked out by hand, to pin the formula rather than a property."""
    sc = np.array([[0.0, 3.0, 4.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    fc = np.array([[0.0, 4.0, 3.0], [4.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    # row 0: dot = 3*4 + 4*3 = 24; |sc| = 5, |fc| = 5; 24 / 25 = 0.96
    assert global_coupling(sc, fc)[0] == pytest.approx(0.96)


def test_global_keeps_negative_fc():
    """Negative FC must contribute, not be clipped: the brief is explicit."""
    sc = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    fc = np.array([[0.0, 1.0, -1.0], [1.0, 0.0, 1.0], [-1.0, 1.0, 0.0]])
    # row 0: dot = 1*1 + 1*(-1) = 0, so the negative entry cancels the positive.
    assert global_coupling(sc, fc)[0] == pytest.approx(0.0)


def test_constant_profiles_become_nan():
    """A vertex whose row never varies carries no coupling information."""
    sc = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]])
    fc = np.ones((3, 3))  # every column constant
    assert np.isnan(global_coupling(sc, fc)).all()


def test_triangular_input_is_symmetrized():
    """Passing the upper triangle with triangular=True matches the full matrix."""
    full = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]])
    upper = np.triu(full)
    np.testing.assert_allclose(
        global_coupling(upper, upper, triangular=True), global_coupling(full, full)
    )


# --- discrete --------------------------------------------------------------


_SC4 = np.array(
    [[0.0, 1.0, 5.0, 3.0], [1.0, 0.0, 2.0, 4.0], [5.0, 2.0, 0.0, 6.0], [3.0, 4.0, 6.0, 0.0]]
)
_FC4 = np.array(
    [[0.0, 2.0, 3.0, 1.0], [2.0, 0.0, 9.0, 4.0], [3.0, 9.0, 0.0, 7.0], [1.0, 4.0, 7.0, 0.0]]
)


def test_discrete_and_global_differ_as_pearson_and_cosine():
    """Both worked out by hand on the same row, which pins each formula.

    sc row 0 = [0, 1, 5, 3], fc row 0 = [0, 2, 3, 1].

    Cosine (global): dot = 0*0 + 1*2 + 5*3 + 3*1 = 20, |sc| = sqrt(35),
    |fc| = sqrt(14), so 20 / sqrt(490) = 0.9035079.

    Pearson (discrete) over the other entries alone, [1, 5, 3] and [2, 3, 1]
    (Eq. 8: "all other ROIs"): centring gives sc = [-2, 2, 0] and fc = [0, 1, -1];
    dot = 2, |sc| = sqrt(8), |fc| = sqrt(2), so 2 / 4 = 0.5.
    """
    assert global_coupling(_SC4, _FC4)[0] == pytest.approx(20 / np.sqrt(490))
    assert discrete_coupling(_SC4, _FC4)[0] == pytest.approx(0.5)

    # And they are genuinely different numbers, not the same one twice.
    assert global_coupling(_SC4, _FC4)[0] != pytest.approx(discrete_coupling(_SC4, _FC4)[0])


def test_discrete_leaves_each_regions_own_entry_out():
    """The reference's corr2 kept the zeroed own entry as a point; Eq. 8 has the others alone.

    On the row above, corr2 over [0, 1, 5, 3] and [0, 2, 3, 1] centres them to
    [-9/4, -5/4, 11/4, 3/4] and [-3/2, 1/2, 3/2, -1/2]: dot = 13/2, |sc|^2 = 59/4,
    |fc|^2 = 5, so 6.5 / sqrt(73.75) = 0.7569; the package gives 0.5, the others' Pearson.
    """
    assert np.corrcoef(_SC4[0], _FC4[0])[0, 1] == pytest.approx(6.5 / np.sqrt(73.75))
    others = [np.corrcoef(np.delete(_SC4[i], i), np.delete(_FC4[i], i))[0, 1] for i in range(4)]
    np.testing.assert_allclose(discrete_coupling(_SC4, _FC4), others, rtol=1e-12)


def test_the_matlab_comparisons_put_the_reference_form_back():
    """tests/reference/reference_coupling.py: corr2 over each whole row, as calculate_sfc_dct.m.

    The package has no switch back to it; the comparisons with MATLAB use this.
    """
    assert discrete_as_the_reference(_SC4, _FC4)[0] == pytest.approx(6.5 / np.sqrt(73.75))
    whole = [np.corrcoef(_SC4[i], _FC4[i])[0, 1] for i in range(4)]
    np.testing.assert_allclose(discrete_as_the_reference(_SC4, _FC4), whole, rtol=1e-12)
    np.testing.assert_allclose(
        discrete_as_the_reference(np.triu(_SC4), np.triu(_FC4), triangular=True), whole, rtol=1e-12
    )


def test_a_profile_constant_over_the_other_regions_has_no_discrete_coupling():
    """Its own zero was its only change, and corr2 correlated that zero against the rest."""
    sc, fc = _SC4.copy(), _FC4.copy()
    fc[0, 1:] = fc[1:, 0] = 0.5  # region 0's FC is the same with every other region
    assert np.isnan(discrete_coupling(sc, fc)[0])
    assert np.isfinite(np.corrcoef(sc[0], fc[0])[0, 1])  # what corr2 over the whole row gave


def test_centring_is_what_separates_the_two_forms():
    """Shift a row uniformly and only the cosine moves.

    The diagonal is cleared after any shift, so a shifted matrix is not a
    uniformly shifted *row*. Comparing the helpers directly avoids that; the
    Pearson form leaves the row's own entry, here its first, out.
    """
    from sbci.coupling import _cosine_rows, _pearson_others

    sc = np.array([[0.0, 1.0, 2.0, 6.0]])
    fc = np.array([[0.0, 2.0, 3.0, 4.0]])
    own = np.array([0])

    np.testing.assert_allclose(_pearson_others(sc, fc, own), _pearson_others(sc, fc + 10.0, own))
    assert not np.allclose(_cosine_rows(sc, fc), _cosine_rows(sc, fc + 10.0))


def test_discrete_of_identical_matrices_is_one(symmetric):
    np.testing.assert_allclose(discrete_coupling(symmetric, symmetric), 1.0)


def test_a_region_that_is_nan_throughout_is_skipped_not_spread():
    """``to_atlas(how="mean")`` gives an empty region a NaN row; it must not make every region NaN.

    The empty region is dropped like a constant profile and comes out NaN
    itself; the others are correlated over the regions that exist, exactly as
    if the empty one had never been in the atlas.
    """
    rng = np.random.default_rng(0)
    n = 6
    sc = rng.random((n, n))
    sc = sc + sc.T
    fc = rng.random((n, n)) - 0.5
    fc = fc + fc.T
    np.fill_diagonal(sc, 0.0)
    np.fill_diagonal(fc, 0.0)
    expected = discrete_coupling(sc, fc)

    def with_empty(matrix):
        return np.insert(np.insert(matrix, 2, np.nan, axis=0), 2, np.nan, axis=1)

    result = discrete_coupling(with_empty(sc), with_empty(fc))
    assert np.isnan(result[2]) and np.isfinite(np.delete(result, 2)).all()
    np.testing.assert_allclose(np.delete(result, 2), expected)
    # SC aggregated by mass has zeros there instead of NaN: the same answer
    sc_mass = with_empty(sc)
    sc_mass[2, :] = 0.0
    sc_mass[:, 2] = 0.0
    np.testing.assert_allclose(np.delete(discrete_coupling(sc_mass, with_empty(fc)), 2), expected)
    for compute in (global_coupling, lambda a, b: local_coupling(a, b, np.ones(n + 1), min_area=1)):
        out = compute(with_empty(sc), with_empty(fc))
        assert np.isnan(out[2]) and np.isfinite(np.delete(out, 2)).all()


def test_to_atlas_matrices_with_an_empty_region_couple_region_by_region(connectome):
    """End to end: an atlas with a region that has no cortical vertex, SC by mass and FC by mean.

    Four regions of one vertex each, so that every region has three others to be
    correlated over: Eq. 8 leaves a region's own entry out, and two regions would
    leave each one point, no correlation.
    """
    from sbci.atlas import Atlas

    fc, _ = _toy_pair(connectome)
    labels = np.array([1, 2, 3, 4, 0])
    gappy = Atlas(name="gappy", labels=labels, names=("A", "B", "C", "D", "E"))
    full = Atlas(name="full", labels=labels, names=("A", "B", "C", "D"))
    sc_m, fc_m = connectome.to_atlas(gappy), fc.to_atlas(gappy)
    assert np.isnan(fc_m[4]).all() and (sc_m[4] == 0.0).all()
    result = discrete_coupling(sc_m, fc_m)
    assert np.isnan(result[4]) and np.isfinite(result[:4]).all()
    np.testing.assert_allclose(
        result[:4], discrete_coupling(connectome.to_atlas(full), fc.to_atlas(full))
    )
    # both by mean, so both carry the NaN row
    both = discrete_coupling(connectome.to_atlas(gappy, how="mean"), fc_m)
    assert np.isnan(both[4]) and np.isfinite(both[:4]).all()


def test_two_regions_leave_each_one_point_and_no_correlation():
    """With its own entry left out, a region of a two-region atlas has one other: no correlation."""
    sc = np.array([[0.0, 2.0], [2.0, 0.0]])
    fc = np.array([[0.0, 0.5], [0.5, 0.0]])
    assert np.isnan(discrete_coupling(sc, fc)).all()


def test_an_empty_region_does_not_bring_back_a_region_without_sc():
    """A zero SC profile with the empty region's NaN in it is still constant, and still dropped.

    A NaN equals nothing, so the NaN made that profile pass for varying: it was
    kept, entered every other region's comparison, and adding an empty region
    to six changed all five values. Every form now gives the regions present
    exactly what it gives without the empty one.
    """
    rng = np.random.default_rng(0)
    n = 6
    sc = rng.random((n, n))
    sc = sc + sc.T
    fc = rng.random((n, n)) - 0.5
    fc = fc + fc.T
    np.fill_diagonal(sc, 0.0)
    np.fill_diagonal(fc, 0.0)
    sc[2, :] = 0.0  # region 2 has no SC
    sc[:, 2] = 0.0

    def with_empty(matrix):
        return np.pad(matrix, (0, 1), constant_values=np.nan)

    def local(a, b, **kwargs):
        return local_coupling(a, b, np.ones(a.shape[0], dtype=int), min_area=1, **kwargs)

    for compute in (global_coupling, discrete_coupling, local):
        expected = compute(sc, fc)
        assert np.isnan(expected[2]) and np.isfinite(np.delete(expected, 2)).all()
        result = compute(with_empty(sc), with_empty(fc))
        assert np.isnan(result[n])
        np.testing.assert_array_equal(result[:n], expected)
        upper = compute(np.triu(with_empty(sc)), np.triu(with_empty(fc)), triangular=True)
        np.testing.assert_array_equal(upper[:n], compute(np.triu(sc), np.triu(fc), triangular=True))


def test_an_atlas_with_an_empty_region_and_one_without_sc_couples_as_without_the_empty_one(
    sc_metadata,
):
    """End to end, through ``to_atlas``: region D has no streamline, region E no cortical vertex.

    E covers only the medial wall, so FC by mean reads NaN along its row and
    column, and so does SC by mean. With SC by mass or by mean, D comes out NaN
    and A to C exactly as on the same atlas without E.
    """
    from sbci.atlas import Atlas
    from sbci.connectome import ContinuousConnectome
    from sbci.grid import to_condensed
    from sbci.metadata import template

    rng = np.random.default_rng(3)
    n = 7
    area = rng.uniform(1.0, 3.0, n)
    mask = np.arange(n) < 6  # vertex 6 is the medial wall
    structural = rng.random((n, n))
    structural = structural + structural.T
    structural[[5, 6], :] = 0.0  # no streamline ends at vertex 5, nor on the medial wall
    structural[:, [5, 6]] = 0.0
    np.fill_diagonal(structural, 0.0)
    structural /= area @ structural @ area
    functional = np.tanh(rng.standard_normal((n, n)))
    functional = (functional + functional.T) / 2
    functional[6, :] = 0.0
    functional[:, 6] = 0.0
    fc_metadata = template(
        "fc",
        normalization="none",
        registration_reference="fsaverage",
        pipeline_version="test",
        container_version="test",
        fc_nuisance_model="none",
    )
    sc, fc = (
        ContinuousConnectome(
            data=to_condensed(matrix).astype(np.float32), area=area, mask=mask, metadata=metadata
        )
        for matrix, metadata in ((structural, sc_metadata), (functional, fc_metadata))
    )
    gappy = Atlas(name="gappy", labels=np.array([1, 1, 2, 3, 3, 4, 5]), names=tuple("ABCDE"))
    full = Atlas(name="full", labels=np.array([1, 1, 2, 3, 3, 4, 0]), names=tuple("ABCD"))
    fc_gappy, fc_full = fc.to_atlas(gappy), fc.to_atlas(full)
    assert np.isnan(fc_gappy[4]).all()
    for how in ("mass", "mean"):
        sc_gappy, sc_full = sc.to_atlas(gappy, how=how), sc.to_atlas(full, how=how)
        assert np.all(sc_gappy[3, :3] == 0.0)  # D has no SC
        expected = discrete_coupling(sc_full, fc_full)
        assert np.isnan(expected[3]) and np.isfinite(expected[:3]).all()
        result = discrete_coupling(sc_gappy, fc_gappy)
        assert np.isnan(result[4])
        np.testing.assert_array_equal(result[:4], expected)


# --- local -----------------------------------------------------------------


def test_local_suppresses_small_regions(symmetric):
    """Below min_area a similarity is inflated, so the reference returns NaN."""
    labels = np.array([1, 1, 2, 2])
    assert np.isnan(local_coupling(symmetric, symmetric, labels)).all()


def test_local_computes_where_a_region_is_large_enough():
    n = 2 * MIN_AREA
    rng = np.random.default_rng(0)
    matrix = rng.random((n, n))
    matrix = matrix + matrix.T
    np.fill_diagonal(matrix, 0.0)

    labels = np.repeat([1, 2], MIN_AREA)
    result = local_coupling(matrix, matrix, labels)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, 1.0)


def test_local_mixes_large_and_small_regions():
    """Only the undersized region is NaN; the rest still computes."""
    n = MIN_AREA + 3
    rng = np.random.default_rng(1)
    matrix = rng.random((n, n))
    matrix = matrix + matrix.T
    np.fill_diagonal(matrix, 0.0)

    labels = np.array([1] * MIN_AREA + [2, 2, 2])
    result = local_coupling(matrix, matrix, labels)
    assert np.isfinite(result[:MIN_AREA]).all()
    assert np.isnan(result[MIN_AREA:]).all()


def test_local_rejects_mismatched_labels(symmetric):
    with pytest.raises(ValueError, match="labels for"):
        local_coupling(symmetric, symmetric, np.array([1, 2]))


def test_label_zero_is_no_region():
    """The reference pooled label 0 -- Gordon's 1,358 unlabelled cortical vertices -- as one region.

    Its vertices are NaN; every other region is what it was, and giving label 0 a
    label of its own computes what the reference computed for them.
    """
    n = 3 * MIN_AREA
    rng = np.random.default_rng(5)
    sc, fc = rng.random((n, n)), rng.standard_normal((n, n))
    sc, fc = sc + sc.T, fc + fc.T
    labels = np.repeat([0, 1, 2], MIN_AREA)
    result = local_coupling(sc, fc, labels)
    assert np.isnan(result[:MIN_AREA]).all() and np.isfinite(result[MIN_AREA:]).all()
    as_reference = local_coupling(sc, fc, np.where(labels == 0, 3, labels))
    np.testing.assert_array_equal(result[MIN_AREA:], as_reference[MIN_AREA:])
    assert np.isfinite(as_reference[:MIN_AREA]).all()


# --- shape and argument checks ---------------------------------------------


def test_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="SC is"):
        global_coupling(np.zeros((3, 3)), np.zeros((4, 4)))


def test_rejects_a_nonsquare_matrix():
    with pytest.raises(ValueError, match="square matrices"):
        global_coupling(np.zeros((3, 4)), np.zeros((3, 4)))


# --- the connectome entry point --------------------------------------------


def test_coupling_rejects_two_structural_connectomes(connectome):
    with pytest.raises(ValueError, match="structural connectome"):
        structure_function_coupling(connectome, connectome)


def test_coupling_rejects_an_unknown_scope(connectome):
    with pytest.raises(ValueError, match="scope must be one of"):
        structure_function_coupling(connectome, connectome, scope="elsewhere")


def test_region_scope_needs_labels(connectome, sc_metadata):
    """scope='region' is meaningless without a parcellation, and says so."""
    from sbci.metadata import template

    fc = type(connectome)(
        data=connectome.data,
        area=connectome.area,
        mask=connectome.mask,
        metadata=template(
            "fc",
            normalization="none",
            registration_reference="fsaverage",
            pipeline_version="test",
            container_version="test",
            fc_nuisance_model="none",
        ),
    )
    with pytest.raises(ValueError, match="needs labels="):
        structure_function_coupling(connectome, fc, scope="region")


def _toy_pair(connectome):
    """The toy SC with a toy FC of signed correlations on the same five vertices."""
    from sbci.connectome import ContinuousConnectome
    from sbci.grid import to_condensed
    from sbci.metadata import template

    correlations = np.array(
        [
            [0.0, 0.8, 0.3, -0.2, 0.0],
            [0.8, 0.0, 0.5, 0.1, 0.0],
            [0.3, 0.5, 0.0, 0.6, 0.0],
            [-0.2, 0.1, 0.6, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    fc = ContinuousConnectome(
        data=to_condensed(correlations).astype(np.float32),
        area=connectome.area,
        mask=connectome.mask,
        metadata=template(
            "fc",
            normalization="none",
            registration_reference="fsaverage",
            pipeline_version="test",
            container_version="test",
            fc_nuisance_model="none",
        ),
    )
    return fc, correlations


def test_the_connectome_entry_point_matches_the_array_functions(connectome):
    """The method is the array functions on the stored (float32) values, expanded in float64."""
    fc, _ = _toy_pair(connectome)
    sc_dense, fc_dense = connectome.dense(np.float64), fc.dense(np.float64)
    labels = np.array([1, 1, 2, 2, 0])
    np.testing.assert_array_equal(connectome.coupling(fc), global_coupling(sc_dense, fc_dense))
    np.testing.assert_array_equal(
        connectome.coupling(fc, scope="discrete"), discrete_coupling(sc_dense, fc_dense)
    )
    np.testing.assert_array_equal(
        connectome.coupling(fc, scope="region", labels=labels, min_area=1),
        local_coupling(sc_dense, fc_dense, labels, min_area=1),
    )


def test_labels_without_the_region_scope_are_refused_plainly(connectome):
    fc, _ = _toy_pair(connectome)
    with pytest.raises(ValueError, match="labels= goes with scope='region'"):
        connectome.coupling(fc, labels=np.ones(5, dtype=int))


def test_connectomes_on_different_grids_are_refused(connectome):
    from sbci.connectome import ContinuousConnectome
    from sbci.grid import to_condensed

    fc, _ = _toy_pair(connectome)
    smaller = ContinuousConnectome(
        data=to_condensed(np.zeros((4, 4))).astype(np.float32),
        area=fc.area[:4],
        mask=fc.mask[:4],
        metadata=fc.metadata,
    )
    with pytest.raises(ValueError, match="different grids"):
        connectome.coupling(smaller)


def test_an_empty_one_vertex_region_changes_no_other_region():
    """Its undefined diagonal is no variation: a region with no SC is dropped, NaN and all.

    ``to_atlas(how="mean")`` leaves the diagonal of a one-vertex region NaN.
    Global coupling keeps the diagonal, and the constancy test took the NaN
    for a change, so a region with no SC stayed in every other region's
    comparison (fourth review). Discrete coupling, which clears the diagonal,
    never did.
    """
    import numpy as np

    from sbci.coupling import discrete_coupling, global_coupling

    rng = np.random.default_rng(12)
    k = 7
    sc = rng.random((10, 10))
    sc = sc + sc.T
    fc = np.tanh(rng.standard_normal((10, 10)))
    fc = (fc + fc.T) / 2
    sc[k, :] = sc[:, k] = 0.0
    sc[k, k] = fc[k, k] = np.nan
    keep = np.arange(10) != k
    block = np.ix_(keep, keep)
    for form in (global_coupling, discrete_coupling):
        with_it = form(sc, fc)
        np.testing.assert_allclose(with_it[keep], form(sc[block], fc[block]), rtol=1e-12)
        assert np.isnan(with_it[k])


def test_the_constancy_test_is_the_references_on_a_matrix_without_nan():
    """``~all(~diff(x))`` and the NaN-aware test agree wherever there is no NaN."""
    import numpy as np

    from sbci.coupling import _nonconstant

    rng = np.random.default_rng(13)
    matrix = rng.integers(0, 3, size=(6, 40)).astype(float)
    matrix[:, :8] = matrix[0, :8]  # constant columns
    reference = ~np.all(np.diff(matrix, axis=0) == 0, axis=0)
    np.testing.assert_array_equal(_nonconstant(matrix), reference)


def test_a_one_vertex_region_keeps_its_global_coupling():
    """Its self-connection is undefined (NaN on the diagonal); its profile is not.

    Global coupling keeps the diagonal, and the NaN there made the region's whole
    value NaN -- for every one of Schaefer-1000's 21 one-vertex regions.
    """
    rng = np.random.default_rng(4)
    sc = rng.random((5, 5))
    sc = sc + sc.T
    fc = np.corrcoef(rng.standard_normal((5, 40)))
    sc[2, 2] = fc[2, 2] = np.nan  # region 2 has one vertex
    result = global_coupling(sc, fc)
    assert np.isfinite(result).all()
    others = np.arange(5) != 2
    row_sc, row_fc = sc[2, others], fc[2, others]
    expected = row_sc @ row_fc / (np.linalg.norm(row_sc) * np.linalg.norm(row_fc))
    assert result[2] == pytest.approx(expected)
    whole = global_coupling(np.nan_to_num(sc), np.nan_to_num(fc))
    np.testing.assert_allclose(result, whole)  # the same as an empty self-pair


def test_a_vertex_whose_label_is_nan_has_no_local_coupling():
    """It matched no region and kept a coupling of 0.0."""
    from sbci.coupling import local_coupling

    rng = np.random.default_rng(0)
    sc, fc = rng.random((40, 40)), rng.standard_normal((40, 40))
    labels = np.repeat([1.0, 2.0], 20)
    labels[:5] = np.nan
    coupled = local_coupling(sc + sc.T, fc + fc.T, labels, min_area=3)
    assert np.isnan(coupled[:5]).all() and np.isfinite(coupled[5:]).all()


# --- the review of 23 November 2026: coupling a block of rows at a time (A1-16) -----------


def _whole(sc, fc, triangular, clear):
    """Both matrices prepared whole, as the package prepared them before it read blocks."""
    sc, fc = np.array(sc, dtype=np.float64), np.array(fc, dtype=np.float64)
    if triangular:
        sc, fc = sc + sc.T, fc + fc.T
    if clear or triangular:
        np.fill_diagonal(sc, 0.0)
        np.fill_diagonal(fc, 0.0)
    else:
        undefined = np.isnan(np.diagonal(sc)) | np.isnan(np.diagonal(fc))
        sc[undefined, undefined] = 0.0
        fc[undefined, undefined] = 0.0
    return sc, fc


def _usable_whole(sc, fc):
    """The usable vertices, judged on the whole matrices."""
    from sbci.coupling import _nonconstant

    def nan_throughout(matrix):
        off = ~np.eye(matrix.shape[0], dtype=bool)
        return np.all(np.isnan(matrix) | ~off, axis=0)

    present = ~nan_throughout(fc) & ~nan_throughout(sc)
    if present.all():
        return _nonconstant(fc) & _nonconstant(sc)
    usable = np.zeros(sc.shape[0], dtype=bool)
    block = np.ix_(present, present)
    usable[present] = _nonconstant(fc[block]) & _nonconstant(sc[block])
    return usable


def _as_on_the_whole_matrices(form, sc, fc, labels=None, triangular=False, min_area=MIN_AREA):
    """Each form as the package computed it before A1-16: on the whole usable block at once.

    ``"discrete, the reference's"`` is the discrete form as it was before A1-08 too, corr2
    over whole rows, the zeroed own entry kept.
    """
    from sbci.coupling import _cosine_rows

    sc, fc = _whole(sc, fc, triangular, clear=form != "global")
    usable = _usable_whole(sc, fc)
    out = np.full(sc.shape[0], np.nan)
    if not usable.any():
        return out
    block = np.ix_(usable, usable)
    sc_u, fc_u = sc[block], fc[block]
    if form == "global":
        out[usable] = _cosine_rows(sc_u, fc_u)
    elif form == "discrete, the reference's":  # corr2 over whole rows, as before item 42
        centred = (m - m.mean(axis=1, keepdims=True) for m in (sc_u, fc_u))
        out[usable] = _cosine_rows(*centred)
    else:
        labels_u = np.asarray(labels).ravel()[usable]
        result = np.full(sc_u.shape[0], np.nan)
        for region in np.unique(labels_u):
            member = labels_u == region
            if region != 0 and member.sum() >= min_area:
                result[member] = _cosine_rows(
                    sc_u[np.ix_(member, member)], fc_u[np.ix_(member, member)]
                )
        out[usable] = result
    return out


def _reference(form, sc, fc, labels=None, triangular=False, min_area=MIN_AREA):
    """Each form's definition on whole matrices, row by row: what the blocks have to meet."""
    sc, fc = _whole(sc, fc, triangular, clear=form != "global")
    usable = _usable_whole(sc, fc)
    out = np.full(sc.shape[0], np.nan)
    index = np.flatnonzero(usable)
    block_sc, block_fc = sc[np.ix_(usable, usable)], fc[np.ix_(usable, usable)]

    def cosine(a, b):
        norms = np.linalg.norm(a) * np.linalg.norm(b)
        return a @ b / norms if norms > 0 else np.nan

    for k, vertex in enumerate(index):
        a, b = block_sc[k], block_fc[k]
        if form == "global":
            out[vertex] = cosine(a, b)
        elif form == "discrete":
            a, b = np.delete(a, k), np.delete(b, k)
            out[vertex] = cosine(a - a.mean(), b - b.mean())
        elif labels[vertex] != 0:
            member = labels[index] == labels[vertex]
            if member.sum() >= min_area:
                out[vertex] = cosine(a[member], b[member])
    return out


def _awkward_pair(n, seed):
    """Random symmetric matrices with what the forms handle apart: empty, constant and NaN rows."""
    rng = np.random.default_rng(seed)
    sc, fc = rng.random((n, n)), np.tanh(rng.standard_normal((n, n)))
    sc, fc = (sc + sc.T) / 2, (fc + fc.T) / 2
    np.fill_diagonal(sc, 0.0)
    np.fill_diagonal(fc, 0.0)
    sc[3, :] = sc[:, 3] = 0.0  # a vertex without SC
    fc[5, :] = fc[:, 5] = 0.25  # FC constant off the diagonal
    sc[7, :] = sc[:, 7] = fc[7, :] = fc[:, 7] = np.nan  # an empty region, as to_atlas gives it
    sc[9, 9] = fc[9, 9] = np.nan  # a one-vertex region's undefined self-pair
    return sc, fc


def _three_forms(sc, fc, labels, triangular, min_area):
    return (
        ("global", global_coupling(sc, fc, triangular=triangular)),
        ("discrete", discrete_coupling(sc, fc, triangular=triangular)),
        ("region", local_coupling(sc, fc, labels, min_area=min_area, triangular=triangular)),
    )


@pytest.mark.parametrize("block", [1, 3, 7, 256])
@pytest.mark.parametrize("triangular", [False, True])
def test_reading_blocks_of_rows_changes_nothing(monkeypatch, block, triangular):
    """The blocks give each form's definition on the whole matrices, NaN pattern and all."""
    from sbci import coupling

    monkeypatch.setattr(coupling, "BLOCK", block)
    n = 40
    sc, fc = _awkward_pair(n, seed=block)
    if triangular:
        sc, fc = np.triu(np.nan_to_num(sc)), np.triu(np.nan_to_num(fc))
    labels = np.repeat([0, 1, 2, 3], n // 4)
    for form, got in _three_forms(sc, fc, labels, triangular, min_area=3):
        expected = _reference(form, sc, fc, labels, triangular, min_area=3)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(expected), err_msg=form)
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15, err_msg=form)


@pytest.mark.parametrize("block", [1, 64, 256])
@pytest.mark.parametrize("triangular", [False, True])
def test_blocks_give_the_whole_matrix_computation_to_the_bit(monkeypatch, block, triangular):
    """Every row is summed as it was on the whole matrices: the results are the same bits.

    Selecting a block's columns with ``block[:, keep]`` lays the result out column by
    column, which sums each row in another order and moved it by up to 5e-15. The
    discrete form is held to the whole matrices' bits through the reference's form the
    MATLAB comparisons use (``tests/reference/reference_coupling.py``), which is the
    package's discrete form before A1-08; leaving the own entry out is new arithmetic,
    held to its definition by the test above.
    """
    from sbci import coupling

    monkeypatch.setattr(coupling, "BLOCK", block)
    n = 300
    sc, fc = _awkward_pair(n, seed=11)
    if triangular:
        sc, fc = np.triu(np.nan_to_num(sc)), np.triu(np.nan_to_num(fc))
    labels = np.repeat([0, 1, 2, 3], n // 4)
    for form, got in _three_forms(sc, fc, labels, triangular, min_area=3):
        if form == "discrete":
            form = "discrete, the reference's"
            got = discrete_as_the_reference(sc, fc, triangular=triangular)
        expected = _as_on_the_whole_matrices(form, sc, fc, labels, triangular, min_area=3)
        np.testing.assert_array_equal(got, expected, err_msg=form)


def test_the_arrays_given_are_left_as_they_were():
    sc, fc = _awkward_pair(20, seed=2)
    before = sc.copy(), fc.copy()
    for compute in (
        global_coupling,
        discrete_coupling,
        lambda a, b, **k: local_coupling(a, b, np.ones(20), min_area=2, **k),
    ):
        compute(sc, fc)
        compute(sc, fc, triangular=True)
        np.testing.assert_array_equal(sc, before[0])
        np.testing.assert_array_equal(fc, before[1])


def test_a_connectome_pair_couples_from_its_stored_triangles_as_from_its_matrices():
    """The rows built from the stored triangle are the dense matrix's rows: the same bits."""
    import sbci

    sc, fc = sbci.example("sc"), sbci.example("fc")
    labels = sbci.load_atlas("Desikan").labels
    sc_dense, fc_dense = sc.dense(np.float64), fc.dense(np.float64)
    np.testing.assert_array_equal(sc.coupling(fc), global_coupling(sc_dense, fc_dense))
    np.testing.assert_array_equal(
        sc.coupling(fc, scope="discrete"), discrete_coupling(sc_dense, fc_dense)
    )
    np.testing.assert_array_equal(
        sc.coupling(fc, scope="region", labels=labels), local_coupling(sc_dense, fc_dense, labels)
    )


def test_coupling_holds_no_dense_matrix():
    """sc.coupling(fc) peaked at 1.8 GB, expanding both matrices and copying them twice more."""
    import tracemalloc

    import sbci

    sc, fc = sbci.example("sc"), sbci.example("fc")
    labels = sbci.load_atlas("Desikan").labels
    for scope, kwargs in (("global", {}), ("discrete", {}), ("region", {"labels": labels})):
        tracemalloc.start()
        sc.coupling(fc, scope=scope, **kwargs)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 100e6, (scope, peak)  # one 5124 x 5124 float64 matrix is 210 MB


def test_labels_take_an_atlas_and_the_discrete_form_an_atlas():
    """labels="Desikan" was read as one label for 5,124 vertices, and refused."""
    import sbci

    sc, fc = sbci.example("sc"), sbci.example("fc")
    desikan = sbci.load_atlas("Desikan")
    by_labels = sc.coupling(fc, scope="region", labels=desikan.labels)
    np.testing.assert_array_equal(sc.coupling(fc, scope="region", labels="Desikan"), by_labels)
    np.testing.assert_array_equal(sc.coupling(fc, scope="region", labels=desikan), by_labels)
    dense = sc.dense(np.float64), fc.dense(np.float64)
    np.testing.assert_array_equal(local_coupling(*dense, "Desikan"), by_labels)
    regions = sc.coupling(fc, scope="discrete", atlas="Desikan")
    expected = discrete_coupling(sc.to_atlas(desikan, how="mean"), fc.to_atlas(desikan))
    assert regions.shape == (68,)
    np.testing.assert_array_equal(regions, expected)
    np.testing.assert_array_equal(sc.coupling(fc, scope="discrete", atlas=desikan), expected)
    with pytest.raises(ValueError, match="atlas= goes with scope='discrete'"):
        structure_function_coupling(sc, fc, scope="global", atlas="Desikan")
    with pytest.raises(ValueError, match="atlas= goes with scope='discrete'"):
        sc.coupling(fc, scope="region", labels="Desikan", atlas="Desikan")
    with pytest.raises(ValueError, match="5124 labels for 3 vertices"):
        local_coupling(np.eye(3), np.eye(3), "Desikan")


def test_a_connectome_pair_takes_only_its_scopes_keywords():
    import sbci

    sc, fc = sbci.example("sc"), sbci.example("fc")
    with pytest.raises(TypeError, match="scope='global' takes no min_area"):
        sc.coupling(fc, scope="global", min_area=3)
    with pytest.raises(TypeError, match="scope='discrete' takes no min_area"):
        sc.coupling(fc, scope="discrete", min_area=3)
    with pytest.raises(TypeError, match="scope='region' takes no bandwidth"):
        sc.coupling(fc, scope="region", labels=np.ones(sc.n_vertices), bandwidth=1)
