"""
Absolute checks on the geometry of the voxelization kernel.

``frame_interp_global`` no longer strides the whole grid per atom; it visits the
integer bounding box of the atom's cutoff ball. Two details make that delicate:

* the two passes cover **different** extents. The normalizer runs over the
  buffered grid, which overhangs the output by ``buff_dim`` on every face, while
  the scatter runs only over ``[0, dims)``. An interior atom therefore deposits
  its whole weight and an atom near a face deposits only the part that lands on
  the grid. Collapsing the two boxes into one is the natural refactoring slip and
  changes every edge atom.
* the bounds come from ``ceilf``/``floorf`` on the ball, so an off-by-one drops
  the outermost shell of contributing points.

Neither shows up in a test that compares one code path against another, because
both paths move together. ``test_dynamic_feature_frames`` passes with the ball
shrunk by a voxel per side, and the whole suite passes with the two boxes
collapsed. So everything here is *absolute*: a NumPy oracle, conservation of
weight, and the support of the kernel.

The oracle is deliberately a naive float64 transcription of what the kernel is
specified to do -- not of how it does it -- so it stays a real second opinion.
Agreement is ~2e-07, limited by the kernel's float math and atomicAdd ordering.
"""

import numpy as np
import pytest


def _extension_built():
    try:
        from nearl import all_actions  # noqa: F401
    except ImportError:
        return False
    return True


requires_extension = pytest.mark.skipif(
    not _extension_built(),
    reason="nearl.all_actions is not built (no nvcc in this environment)",
)

PLACEHOLDER = 99999.0
RTOL = 5e-6  # ~25x headroom over the measured 2e-07


def voxelize(coords, weights, dims, spacing, cutoff, sigma):
    from nearl import all_actions

    return all_actions.frame_voxelize(
        np.asarray(coords, np.float32),
        np.asarray(weights, np.float32),
        np.asarray(dims, dtype=int),
        spacing,
        cutoff,
        sigma,
        0,
    ).astype(np.float64)


def oracle(coords, weights, dims, spacing, cutoff, sigma):
    """What the kernel is specified to compute, in float64.

    Grid point i sits at ``i * spacing``. Each atom is normalized over the
    buffered grid and deposits only into ``[0, dims)``. Use NumPy C order
    with axes (x, y, z), matching the public grid shape.
    """
    dims = np.asarray(dims, dtype=int)
    buff = int((cutoff + spacing) / spacing)
    extent = dims
    out = np.zeros(int(dims.prod()), dtype=np.float64)

    def gauss(d2):
        return np.exp(-0.5 * (np.sqrt(d2) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

    def box(lo_hi):
        axes = [np.arange(lo, hi) for lo, hi in lo_hi]
        return np.meshgrid(*axes, indexing="ij")

    for c, w in zip(np.asarray(coords, float), np.asarray(weights, float)):
        if np.all(c == PLACEHOLDER) or w == 0.0:
            continue

        gx, gy, gz = box([(-buff, extent[a] + buff) for a in range(3)])
        d2 = (
            (c[0] - gx * spacing) ** 2
            + (c[1] - gy * spacing) ** 2
            + (c[2] - gz * spacing) ** 2
        )
        total = gauss(d2[d2 < cutoff * cutoff]).sum()
        if total == 0:
            continue

        gx, gy, gz = box([(0, extent[a]) for a in range(3)])
        d2 = (
            (c[0] - gx * spacing) ** 2
            + (c[1] - gy * spacing) ** 2
            + (c[2] - gz * spacing) ** 2
        )
        inside = d2 < cutoff * cutoff
        flat = np.flatnonzero(inside)
        np.add.at(out, flat, gauss(d2[inside]) * (w / total))
    return out


def rel_diff(a, b):
    return float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-30))


###############################################################################
# Against an independent reference
###############################################################################


@requires_extension
@pytest.mark.parametrize(
    "label,coords",
    [
        ("interior", [[4.0, 4.0, 4.0]]),
        ("on a face", [[0.0, 4.0, 4.0]]),
        ("just inside a face", [[0.2, 4.0, 4.0]]),
        ("outside, ball overlaps", [[-2.0, 4.0, 4.0]]),
        ("outside, beyond cutoff", [[-6.0, 4.0, 4.0]]),
        ("far corner", [[7.9, 7.9, 7.9]]),
        ("corner overhang", [[-1.0, -1.0, -1.0]]),
    ],
)
def test_a_single_atom_matches_the_oracle(label, coords):
    dims, spacing, cutoff, sigma = [16, 16, 16], 0.5, 3.5, 1.5
    w = np.ones(len(coords))
    assert (
        rel_diff(
            oracle(coords, w, dims, spacing, cutoff, sigma),
            voxelize(coords, w, dims, spacing, cutoff, sigma),
        )
        < RTOL
    ), label


@requires_extension
@pytest.mark.parametrize(
    "spacing,cutoff,sigma",
    [(0.5, 3.5, 1.5), (1.0, 4.0, 1.0), (0.25, 2.0, 0.8), (0.5, 1.0, 0.4)],
)
def test_the_parameter_space_matches_the_oracle(spacing, cutoff, sigma):
    """buff_dim and the ball radius both move with spacing and cutoff."""
    rng = np.random.default_rng(4)
    dims = [16, 16, 16]
    coords = rng.random((6, 3)) * 8.0
    weights = rng.random(6) + 0.5
    assert (
        rel_diff(
            oracle(coords, weights, dims, spacing, cutoff, sigma),
            voxelize(coords, weights, dims, spacing, cutoff, sigma),
        )
        < RTOL
    )


@requires_extension
@pytest.mark.parametrize("dims", [[8, 12, 16], [16, 8, 12], [12, 16, 8]])
def test_non_cubic_grids_match_the_oracle(dims):
    """A symmetric grid would hide a swap of the x and z extents."""
    rng = np.random.default_rng(9)
    coords = rng.random((6, 3)) * 4.0
    weights = rng.random(6) + 0.5
    assert (
        rel_diff(
            oracle(coords, weights, dims, 0.5, 3.5, 1.5),
            voxelize(coords, weights, dims, 0.5, 3.5, 1.5),
        )
        < RTOL
    )


###############################################################################
# Conservation: the normalizer is what makes an atom carry its own weight
###############################################################################


@requires_extension
@pytest.mark.parametrize(
    "spacing,cutoff,sigma",
    [(0.5, 3.5, 1.5), (1.0, 4.0, 1.0), (0.25, 2.0, 0.8), (0.5, 6.0, 2.5)],
)
def test_interior_atoms_deposit_exactly_their_weight(spacing, cutoff, sigma):
    """
    A ball that is a shell too small, or a normalizer over the wrong extent,
    both break this. Atoms are kept at least `cutoff` from every face so the
    whole ball lands on the grid.
    """
    dims = np.array([32, 32, 32])
    span = dims[0] * spacing
    rng = np.random.default_rng(12)
    coords = cutoff + rng.random((8, 3)) * (span - 2 * cutoff)
    weights = rng.random(8) + 0.5
    grid = voxelize(coords, weights, dims, spacing, cutoff, sigma)
    assert np.sum(grid) == pytest.approx(np.sum(weights), rel=1e-5)


@requires_extension
def test_an_atom_on_a_face_keeps_only_the_part_inside_the_grid():
    """
    The normalizer covers the whole ball, the scatter stops at the grid, so a
    face atom keeps roughly half its weight. Collapsing the two extents into one
    would renormalize over the truncated ball and hand back the full weight.
    """
    dims = [32, 32, 32]
    one = np.ones(1)
    inside = np.sum(voxelize([[8.0, 8.0, 8.0]], one, dims, 0.5, 3.5, 1.5))
    face = np.sum(voxelize([[0.0, 8.0, 8.0]], one, dims, 0.5, 3.5, 1.5))
    corner = np.sum(voxelize([[0.0, 0.0, 0.0]], one, dims, 0.5, 3.5, 1.5))

    assert inside == pytest.approx(1.0, rel=1e-5)
    assert 0.4 < face < 0.6, face  # about half the ball
    assert 0.05 < corner < 0.2, corner  # about an eighth
    assert corner < face < inside


@requires_extension
def test_padding_and_zero_weights_contribute_nothing():
    dims = [16, 16, 16]
    real = [[4.0, 4.0, 4.0]]
    alone = voxelize(real, [1.0], dims, 0.5, 3.5, 1.5)

    padded = voxelize(
        [[4.0, 4.0, 4.0], [PLACEHOLDER] * 3], [1.0, 1.0], dims, 0.5, 3.5, 1.5
    )
    zeroed = voxelize(
        [[4.0, 4.0, 4.0], [6.0, 6.0, 6.0]], [1.0, 0.0], dims, 0.5, 3.5, 1.5
    )
    assert rel_diff(alone, padded) < RTOL
    assert rel_diff(alone, zeroed) < RTOL


###############################################################################
# Support: where the kernel is allowed to write at all
###############################################################################


@requires_extension
@pytest.mark.parametrize("spacing,cutoff", [(0.5, 3.5), (1.0, 4.0), (0.25, 2.0)])
def test_nothing_is_written_beyond_the_cutoff(spacing, cutoff):
    """
    Every non-zero voxel must lie within `cutoff` of the atom. A ball box that
    is too wide would still pass the oracle comparison, since the inner distance
    test filters it -- but it would show here if the test were ever dropped.
    """
    dims = np.array([32, 32, 32])
    centre = np.array([dims[0] * spacing / 2] * 3)
    grid = voxelize([centre], [1.0], dims, spacing, cutoff, 1.5).reshape(dims)

    idx = np.array(np.nonzero(grid))
    assert idx.size, "the atom deposited nothing"
    # index (i, j, k) of the flat layout corresponds to (x, y, z)
    pos = idx.T * spacing
    dist = np.linalg.norm(pos - centre, axis=1)
    assert dist.max() < cutoff, f"wrote {dist.max():.3f} A away, cutoff {cutoff}"


@requires_extension
def test_a_grid_point_exactly_at_the_cutoff_is_excluded():
    """The kernel tests dist_sq < cutoff_sq, so equality contributes nothing."""
    spacing, cutoff, sigma = 0.5, 3.5, 1.5
    dims = np.array([32, 32, 32])
    # Place the atom so the grid point at index 8 on x sits exactly cutoff away.
    atom = np.array([8 * spacing + cutoff, 8 * spacing, 8 * spacing])
    grid = voxelize([atom], [1.0], dims, spacing, cutoff, sigma).reshape(dims)
    assert grid[8, 8, 8] == 0.0

    nudged = atom.copy()
    nudged[0] -= 0.01  # now just inside
    grid = voxelize([nudged], [1.0], dims, spacing, cutoff, sigma).reshape(dims)
    assert grid[8, 8, 8] > 0.0


@requires_extension
def test_an_atom_far_outside_writes_nothing():
    dims = [16, 16, 16]
    grid = voxelize([[500.0, 500.0, 500.0]], [1.0], dims, 0.5, 3.5, 1.5)
    assert np.count_nonzero(grid) == 0


@requires_extension
def test_cpu_reference_edges_and_strict_cutoff():
    from nearl import all_actions

    dims = [9, 6, 4]
    coords = [[6, 2, 0], [1, -0.5, 2], [2, 4, 3], [0, 0, 0]]
    weights = [3, -1, 0.5, 1]
    expected = oracle(coords, weights, dims, 1, 2, 0.8)
    actual = all_actions._reference_voxelize(coords, weights, dims, 1, 2, 0.8)
    np.testing.assert_allclose(actual, expected.reshape(dims), rtol=RTOL, atol=1e-7)


@requires_extension
def test_absolute_xyz_index_across_grid_commands():
    from nearl import all_actions as a

    dims = (9, 6, 4)
    xyz = np.array([[7, 3, 1]], dtype=np.float32)
    w = np.array([2], dtype=np.float32)
    expected = np.zeros(dims)
    expected[7, 3, 1] = 2
    for result in (
        a.frame_voxelize(xyz, w, dims, 1, 0.75, 1, 0),
        a.frame_observation(xyz, w, dims, 1, 0.75, 12),
        a.density_flow(xyz[None], w[None], dims, 1, 0.75, 1, 1),
        a.marching_observer(xyz[None], w, dims, 1, 0.75, 12, 1),
    ):
        np.testing.assert_allclose(result.reshape(dims), expected, rtol=RTOL)


@requires_extension
def test_auto_translate_is_centered_and_preserves_input():
    from nearl import all_actions

    coords = np.array([[13, 9, -5]], dtype=np.float32)
    saved = coords.copy()
    dims = (8, 8, 8)
    grid = all_actions.frame_voxelize(coords, [1], dims, 1.5, 3, 1, 1).reshape(dims)
    np.testing.assert_array_equal(coords, saved)
    np.testing.assert_allclose(grid, np.rot90(grid, axes=(1, 2)), rtol=RTOL)
    np.testing.assert_allclose(
        grid, oracle([[5.25] * 3], [1], dims, 1.5, 3, 1).reshape(dims), rtol=RTOL
    )


@requires_extension
@pytest.mark.parametrize("suffix", ["", "_dlpack"])
def test_invalid_inputs_fail_before_dispatch(suffix):
    from nearl import all_actions as a

    frame = getattr(a, "frame_voxelize" + suffix)
    extra = [] if suffix else [0]
    for xyz, weights, dims in (
        (1, [1], [3] * 3),
        ([[1, 2]], [1], [3] * 3),
        ([[1, 2, 3]], [[1]], [3] * 3),
        ([[1, 2, 3]], [], [3] * 3),
        ([[1, 2, 3]], [1], [3, 4]),
        ([[1, 2, 3]], [1], [[3, 4, 5]]),
        ([[1, 2, 3]], [1], [3, 0, 3]),
        ([[1, 2, 3]], [1], [65536, 65536, 4]),
    ):
        with pytest.raises(ValueError):
            frame(xyz, weights, dims, 1, 2, 1, *extra)
    for name in ("density_flow", "marching_observer"):
        call = getattr(a, name + suffix)
        with pytest.raises(ValueError):
            call(np.ones((2, 3, 3)), np.ones((3, 2)), [4] * 3, 1, 2, 1, 1)


@requires_extension
@pytest.mark.parametrize("dims", [[1, 7, 11], [13, 1, 17], [11, 5, 1], [41, 37, 43]])
def test_clipped_box_strides(dims):
    """Cover unit strides and non-power-of-two extents over multiple block iterations."""
    spacing, cutoff, sigma = 0.1875, 3.0, 1.0
    edge = (np.array(dims) - 1) * spacing
    coords = np.array([[-0.25, 0.5, 0.125], edge + 0.25, edge / 2], np.float32)
    weights = np.array([1.0, -0.75, 2.0], np.float32)
    args = coords, weights, dims, spacing, cutoff, sigma
    assert rel_diff(oracle(*args), voxelize(*args)) < RTOL


@requires_extension
@pytest.mark.parametrize("atoms", [0, 3])
@pytest.mark.parametrize("cutoff", [1.5, 2.3])
def test_density_channels_match_oracle_and_own_results(atoms, cutoff):
    from nearl import all_actions as cuda

    dims = (5, 6, 8)
    xyz = np.array(
        [
            [[0, 0, 0], [1, 2, 3], [PLACEHOLDER] * 3],
            [[-0.2, 0, 0], [1, 1, 1], [1.5, 2, 3]],
        ],
        np.float32,
    )[:, :atoms]
    weights = np.arange(3 * 2 * atoms, dtype=np.float32).reshape(3, 2 * atoms) - 5
    args = (dims, 0.75, cutoff, 1.0, 1)
    result = cuda._density_channels(xyz, weights, *args)
    cuda._density_channels(xyz, weights * 2, *args)
    for channel, values in enumerate(weights):
        grids = [
            oracle(c, w, *args[:-1]) for c, w in zip(xyz, values.reshape(2, atoms))
        ]
        assert rel_diff(np.mean(grids, axis=0), result[channel]) < RTOL
    for bad in [weights[:0], weights.ravel(), np.zeros((2, 2 * atoms + 1))]:
        with pytest.raises(ValueError):
            cuda._density_channels(xyz, bad, *args)


@requires_extension
def test_eight_density_channels_do_not_share_median_scratch():
    from nearl import all_actions as cuda

    xyz = np.random.default_rng(42).uniform(0, 3, (5, 6, 3)).astype(np.float32)
    weights = np.arange(240, dtype=np.float32).reshape(8, 30) - 125
    args = ((4, 5, 6), 0.75, 2.3, 1.0, 3)
    result = cuda._density_channels(xyz, weights, *args)
    for channel, values in enumerate(weights):
        grids = [oracle(c, w, *args[:-1]) for c, w in zip(xyz, values.reshape(5, 6))]
        assert rel_diff(np.median(grids, axis=0), result[channel]) < RTOL
    with pytest.raises(ValueError):
        cuda._density_channels(xyz, np.zeros((9, 30)), *args)


@requires_extension
@pytest.mark.parametrize("cutoff", [0.5, 1.5, 1.999, 2.0, 2.001, 3.5, 8.0])
def test_normalization_across_warp_and_block_boundaries(cutoff):
    """Cover sparse and dense cutoff boxes, including exact lattice hits."""
    dims = (9, 7, 11)
    coords = np.array(
        [
            [4, 3, 5],
            [1.5, 2.5, 3.5],
            [-0.25, 0, 0],
            [8, 6, 10],
            [PLACEHOLDER] * 3,
            [0, 1, 2],
        ],
        dtype=np.float32,
    )
    weights = np.array([1, -0.75, 2, -1.5, 5, 0], dtype=np.float32)
    args = coords, weights, dims, 1.0, cutoff, 0.875
    assert rel_diff(oracle(*args), voxelize(*args)) < RTOL


@requires_extension
@pytest.mark.parametrize(
    "dims,coord,radius",
    [
        ((19, 13, 1), (8, 6, 0), 8),
        ((17, 15, 11), (-8, 6, 0), 8),
        ((17, 15, 11), (-4, 6, 0), 8),
        ((85, 85, 85), (42, 42, 42), 42),
        ((13, 14, 17), (30, 2, 0), 8),
        ((42, 43, 44), (20, 20, 20), 20),
        ((66, 65, 67), (32.5, 32, 32.25), 32),
        ((12, 14, 16), (0.5, 0.5, 0.5), 42),
        ((12, 14, 16), (0, 0, 0), 42),
    ],
)
def test_large_cutoff_indexing(dims, coord, radius):
    args = [coord], [1.5], dims, 1.0, float(radius), radius / 3
    assert rel_diff(oracle(*args), voxelize(*args)) < RTOL


@requires_extension
@pytest.mark.parametrize("radius", [7.75, 8.0, 16.0, 32.0])
def test_large_box_fractional_center_and_clipping(radius):
    # Fractional centers cover even box widths. Integral centers and clipped
    # scatter bounds exercise odd widths and partially filled final iterations.
    dims = (35, 38, 40)
    for center in [(15.5, 14.25, 16.75), (0, 2, 1), (-1.25, 37.5, 39)]:
        args = [center], [-0.75], dims, 1.0, radius, radius / 3
        assert rel_diff(oracle(*args), voxelize(*args)) < RTOL


@requires_extension
@pytest.mark.parametrize("radius_sq", [2.75, 18.75, 56.75])
def test_fractional_spacing_cutoff_conserves_single_atom_weight(radius_sq):
    # Several lattice points lie on the cutoff in exact arithmetic. Both CUDA
    # passes must make the same inclusion decision after float32 rounding.
    for spacing in np.linspace(0.05, 1.0, 40, dtype=np.float32):
        step = float(spacing)
        center = [10.5 * step] * 3
        radius = np.sqrt(radius_sq) * step
        grid = voxelize([center], [1.0], (22, 22, 22), step, radius, radius / 3)
        assert grid.sum() == pytest.approx(1.0, rel=RTOL), step


@requires_extension
@pytest.mark.parametrize("channels", [4, 7, 8])
def test_large_density_channels_against_oracle(channels):
    from nearl import all_actions as cuda

    xyz = np.array(
        [
            [[1, 2, 3], [4, 3, 5], [PLACEHOLDER] * 3],
            [[0, 0, 0], [1, 1, 1], [1.5, 2, 3]],
        ],
        np.float32,
    )
    weights = np.arange(channels * 6, dtype=np.float32).reshape(channels, 6) - 5
    weights[::2, 0] = 0
    weights[1] = 0
    weights[:-1, 3] = 0
    args = ((17, 18, 19), 0.375, 3.0, 1.0)
    actual = cuda._density_channels(xyz, weights, *args, 1)
    for result, column in zip(actual, weights):
        grids = [oracle(c, w, *args) for c, w in zip(xyz, column.reshape(2, 3))]
        assert rel_diff(np.mean(grids, axis=0), result) < RTOL


@requires_extension
@pytest.mark.parametrize("aggregation", [1, 3])
@pytest.mark.parametrize("cutoff", [2.999, 3.0, 3.001])
def test_shared_normalization_preserves_input_and_zero_channels(aggregation, cutoff):
    from nearl import all_actions as cuda

    xyz = np.array(
        [
            [[0, 0, 0], [1, 2, 1], [50, 0, 0]],
            [[0, 1, 1], [2, 2, 2], [1, 1, 1]],
            [[1, 2, 0], [PLACEHOLDER] * 3, [0, 3, 0]],
        ],
        np.float32,
    )
    weights = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 0, 3, 0, 0, 0, 2, 1, 0],
            [2, -1, 0, 3, 0, 1, -3, 0, 0],
            [0, 0, 0, 0, 0, -2, 1, 0, 0],
        ],
        dtype=np.float32,
    )
    args = ((11, 12, 13), 0.5, cutoff, 1.0)
    reduce = np.mean if aggregation == 1 else np.median
    for columns in (weights, -weights[:3], -weights, weights * 2):
        original = columns.copy()
        actual = cuda._density_channels(xyz, columns, *args, aggregation)
        np.testing.assert_array_equal(columns, original)
        for result, column in zip(actual, original):
            grids = [oracle(c, w, *args) for c, w in zip(xyz, column.reshape(3, 3))]
            assert rel_diff(reduce(grids, axis=0), result) < RTOL


@requires_extension
def test_shared_normalization_zero_total_inside_grid():
    from nearl import all_actions as cuda

    # Every sample lies far enough from this atom for the Gaussian to underflow.
    xyz = np.array([[[1.25, 1.25, 1.25]]], np.float32)
    weights = np.array([[0], [1], [-2], [3]], np.float32)
    args = ((7, 8, 9), 0.5, 3.0, 0.001)
    actual = cuda._density_channels(xyz, weights, *args, 1)
    np.testing.assert_array_equal(actual, 0)


@requires_extension
def test_trajectory_scratch_growth_and_reuse():
    """Large grids should not double scratch just past a power of two."""
    from nearl import all_actions as cuda
    from nearl import commands

    commands.finalize_context()
    commands.init_context()
    try:
        dims = (64, 64, 64)  # One MiB per frame.
        for frames, capacity in [(32, 32), (33, 36), (36, 36), (37, 40), (31, 40)]:
            xyz = np.zeros((frames, 1, 3), dtype=np.float32)
            weights = np.arange(frames, dtype=np.float32)
            # Only the coincident lattice point lies inside the strict cutoff.
            actual = cuda.density_flow(xyz, weights, dims, 1.0, 0.5, 1.0, 1)
            expected = np.zeros(dims, dtype=np.float32)
            expected[0, 0, 0] = weights.mean()
            np.testing.assert_allclose(
                actual.reshape(dims), expected, atol=1e-6, rtol=1e-6
            )
            assert cuda._buffer_capacity("trajectory") == capacity << 20
    finally:
        commands.finalize_context()
    commands.init_context()
    try:
        assert cuda._buffer_capacity("trajectory") == 0
        # A non-aligned grid just above 32 MiB must round up, never down.
        dims = (64, 64, 65)
        xyz = np.empty((32, 0, 3), np.float32)
        result = cuda.density_flow(xyz, np.empty(0, np.float32), dims, 1.0, 0.5, 1.0, 1)
        np.testing.assert_array_equal(result, 0)
        assert cuda._buffer_capacity("trajectory") == 36 << 20
    finally:
        commands.finalize_context()
