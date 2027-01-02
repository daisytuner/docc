import numpy as np
from stencils import convolution_weights, mvm_weights, reference


def test_blocked_convolution_matches_five_point_neighbors_across_pwords_and_halos():
    rows, columns = 4, 128
    x = (
        np.random.default_rng(42)
        .integers(-16, 17, (rows + 2, columns + 128))
        .astype(np.float32)
    )
    blocks = x.reshape(rows + 2, columns // 64 + 2, 64)
    actual = np.zeros((rows, columns // 64, 64), np.float64)
    weights = convolution_weights()
    for dy in range(3):
        for dx in range(3):
            actual += np.einsum(
                "rbi,ij->rbj",
                blocks[dy : dy + rows, dx : dx + columns // 64].astype(np.float64),
                weights[0, dy, dx],
            )
    np.testing.assert_array_equal(
        0.2 * actual.reshape(rows, columns), reference(x, columns)
    )


def test_mvm_row_windows_match_five_point_neighbors_across_pwords_and_halos():
    rows, columns = 4, 128
    x = (
        np.random.default_rng(42)
        .integers(-16, 17, (rows + 2, columns + 128))
        .astype(np.float64)
    )
    packed = np.concatenate([x[dy : dy + rows] for dy in range(3)], axis=1)
    actual = 0.2 * (packed @ mvm_weights(columns // 64))
    np.testing.assert_array_equal(actual, reference(x, columns))
