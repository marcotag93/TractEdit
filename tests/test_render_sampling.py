import numpy as np

from tractedit_pkg.render_sampling import sample_render_ids


def test_skip_percent_preserves_original_ids_and_integer_stride():
    ids = np.arange(100, 300, 2)
    for skip in range(100):
        keep = 100 - skip
        sampled = sample_render_ids(ids, 100 // keep, skip)
        assert len(sampled) == keep
        assert sampled[0] == ids[0]
        assert np.all(np.diff(sampled) > 0)
        assert np.isin(sampled, ids).all()
        if 100 % keep == 0:
            np.testing.assert_array_equal(sampled, ids[::100 // keep])


def test_sample_render_ids_edge_cases():
    ids = np.arange(10, 30, dtype=np.int64)
    np.testing.assert_array_equal(sample_render_ids(ids, 4, 0), ids[::4])
    np.testing.assert_array_equal(sample_render_ids(ids, 0, 0), ids)
    np.testing.assert_array_equal(sample_render_ids(ids, 1, 50), ids[::2])
    assert len(sample_render_ids(ids, 1, 100)) == 0
    assert len(sample_render_ids(np.empty(0, dtype=np.int64), 1, 33)) == 0
