import numpy as np
import pytest
from nibabel.streamlines import ArraySequence

from tractedit_pkg.streamline_length import (
    matching_ids,
    measure_lengths,
    validate_length_bounds,
)


def test_arc_length_and_inclusive_bounds():
    lines = ArraySequence([
        np.array([[0, 0, 0], [3, 0, 0], [3, 4, 0]], dtype=np.float32),
        np.array([[40, 0, 0], [40, 0, 5]], dtype=np.float32),
        np.array([[10, 0, 0], [10, 0, 0]], dtype=np.float32),
    ])
    lengths = measure_lengths(lines)
    np.testing.assert_array_equal(lengths, [7, 5, 0])
    np.testing.assert_array_equal(matching_ids(lengths, (5, 7)), [0, 1])
    np.testing.assert_array_equal(matching_ids(lengths, (7, None)), [0])
    np.testing.assert_array_equal(matching_ids(lengths, (None, 0)), [2])


@pytest.mark.parametrize(
    "bounds",
    [(0, None), (0.0, 0.0), (None, 5.5), [2, 2], (1.25, 10)],
)
def test_validate_length_bounds_accepts_valid_intervals(bounds):
    validate_length_bounds(bounds)


@pytest.mark.parametrize(
    "bounds",
    [
        None,
        (None, None),
        (1,),
        (-1, None),
        (None, -0.1),
        (-0.0, None),
        (None, -0.0),
        (float("nan"), None),
        (None, float("inf")),
        (True, None),
        (5, 4),
        ("1", None),
    ],
)
def test_validate_length_bounds_rejects_invalid_values(bounds):
    with pytest.raises(ValueError):
        validate_length_bounds(bounds)


def test_measure_lengths_handles_unsorted_array_sequence_and_cancel():
    packed = ArraySequence([
        np.array([[0, 0, 0], [3, 0, 0], [3, 4, 0]], dtype=np.float32),
        np.array([[0, 0, 0], [0, 0, 5]], dtype=np.float32),
        np.array([[1, 2, 3]], dtype=np.float32),
    ])
    np.testing.assert_array_equal(measure_lengths(packed[::-1]), [0, 5, 7])
    np.testing.assert_array_equal(measure_lengths(packed[[1, 2, 0]]), [5, 0, 7])
    with pytest.raises(InterruptedError):
        measure_lengths(packed, checkpoint=lambda: (_ for _ in ()).throw(InterruptedError()))
