import numpy as np
import pytest

from OWDSG import OWDSG

N_CHUNKS = 40
CHUNK_SIZE = 100

def make_stream(**kwargs):
    params = dict(n_drifts=2, n_novel=2, n_classes=4, n_chunks=N_CHUNKS,
                  chunk_size=CHUNK_SIZE, random_state=42)
    params.update(kwargs)
    return OWDSG(**params)

def make_dataset(n_classes=6, n_samples=300, n_features=5):
    rng = np.random.RandomState(0)
    y = np.repeat(np.arange(n_classes), n_samples)
    X = 100. * y[:, None] + rng.normal(size=(len(y), n_features))
    return X, y

def centroids(stream, chunk, n_classes):
    X, y = stream.get_chunk(chunk)
    return np.array([X[y == c].mean(axis=0) for c in range(n_classes)])

DRIFT_TYPES = [dict(),
               dict(smooth_drift=True),
               dict(smooth_drift=True, force_overlap=True)]


# Stream structure
@pytest.mark.parametrize('drift', DRIFT_TYPES)
def test_chunk_shapes(drift):
    stream = make_stream(n_features=12, **drift)
    for i in range(N_CHUNKS):
        X, y = stream.get_chunk(i)
        assert X.shape == (CHUNK_SIZE, 12)
        assert y.shape == (CHUNK_SIZE,)
        assert np.isfinite(X).all()

@pytest.mark.parametrize('drift', DRIFT_TYPES)
def test_random_state(drift):
    a, b = make_stream(**drift), make_stream(**drift)
    c = make_stream(**{**drift, 'random_state': 43})
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.y, b.y)
    assert not np.array_equal(a.X, c.X)

def test_ground_truth_even():
    stream = make_stream(n_drifts=2, n_novel=4)
    np.testing.assert_array_equal(stream.get_drift_gt(), [10, 30])
    np.testing.assert_array_equal(stream.get_novel_gt(), [5, 15, 25, 35])

def test_ground_truth_random():
    stream = make_stream(n_drifts=3, n_novel=4, even_gt=False)
    for gt, n_events in ((stream.get_drift_gt(), 3), (stream.get_novel_gt(), 4)):
        assert len(gt) == n_events
        assert (np.diff(gt) > 0).all()
        assert min(gt) >= 0 and max(gt) < N_CHUNKS

def test_no_events():
    stream = make_stream(n_drifts=0, n_novel=0)
    assert len(stream.get_drift_gt()) == 0
    assert len(stream.get_novel_gt()) == 0
    assert set(stream.y) == {0, 1, 2, 3}

def test_weights():
    stream = make_stream(n_novel=0, n_classes=2, weights=[0.25, 0.75])
    for i in range(N_CHUNKS):
        np.testing.assert_array_equal(np.bincount(stream.get_chunk(i)[1]), [25, 75])

def test_feature_projection():
    stream = make_stream(n_features=2, n_informative=2)
    assert stream.get_chunk(0)[0].shape == (CHUNK_SIZE, 2)
    with pytest.raises(ValueError):
        make_stream(n_features=2, n_informative=2, allow_projection=False)


# Novel classes
@pytest.mark.parametrize('drift', DRIFT_TYPES)
def test_novel_classes_appear_progressively(drift):
    stream = make_stream(**drift)
    for i in range(N_CHUNKS):
        n_present = np.sum(np.asarray(stream.get_novel_gt()) <= i)
        assert set(stream.get_chunk(i)[1]) == set(range(4 + n_present))

def test_percentage_novel():
    stream = make_stream(n_novel=1, percentage_novel=0.2)
    start = stream.get_novel_gt()[0]
    for i in range(N_CHUNKS):
        assert np.sum(stream.get_chunk(i)[1] == 4) == (20 if i >= start else 0)

def test_hide_label():
    hidden, visible = make_stream(hide_label=True), make_stream()
    for i in range(N_CHUNKS):
        np.testing.assert_array_equal(hidden.get_chunk(i)[1],
                                      np.minimum(visible.get_chunk(i)[1], 4))
    np.testing.assert_array_equal(hidden.y, visible.y)


# Real datasets
def test_real_data_samples_and_labels():
    X, y = make_dataset()
    stream = make_stream(n_drifts=0, X=X, y=y)
    original = {tuple(sample): label for sample, label in zip(X, y)}
    assert [original[tuple(sample)] for sample in stream.X] == stream.y.tolist()

def test_class_order():
    X, y = make_dataset()
    order = [5, 3, 1, 0, 4, 2]
    stream = make_stream(n_drifts=0, X=X, y=y, class_order=order)
    np.testing.assert_array_equal(np.round(stream.X[:, 0] / 100), np.array(order)[stream.y])

def test_string_labels():
    X, y = make_dataset()
    names = np.array(['a', 'b', 'c', 'd', 'e', 'f'])
    a = make_stream(n_drifts=0, X=X, y=names[y])
    b = make_stream(n_drifts=0, X=X, y=y)
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.y, b.y)

def test_samples_reused_only_after_exhaustion(capsys):
    # 40 chunks x 25 samples = 1000 samples of every known class
    X, y = make_dataset(n_samples=1000)
    stream = make_stream(n_drifts=0, n_novel=0, X=X, y=y)
    assert len(np.unique(stream.X, axis=0)) == len(stream.X)
    assert 'exhausted' not in capsys.readouterr().out

    X, y = make_dataset(n_samples=50)
    stream = make_stream(n_drifts=0, n_novel=0, X=X, y=y)
    assert len(stream.X) == N_CHUNKS * CHUNK_SIZE
    assert 'exhausted' in capsys.readouterr().out

def test_input_data_not_modified():
    X, y = make_dataset()
    X_copy, y_copy = X.copy(), y.copy()
    make_stream(X=X, y=y, smooth_drift=True)
    np.testing.assert_array_equal(X, X_copy)
    np.testing.assert_array_equal(y, y_copy)


# Concept drift
def test_sudden_drift_changes_source_class():
    X, y = make_dataset(n_classes=6)
    stream = make_stream(n_drifts=2, n_novel=0, n_classes=2, X=X, y=y)
    for i in range(N_CHUNKS):
        concept = np.sum(np.asarray(stream.get_drift_gt()) <= i)
        chunk_X, chunk_y = stream.get_chunk(i)
        np.testing.assert_array_equal(np.round(chunk_X[:, 0] / 100), concept * 2 + chunk_y)

def test_smooth_drift_is_gradual():
    X, y = make_dataset()
    stream = make_stream(n_drifts=1, n_novel=0, X=X, y=y, smooth_drift=True)
    # Drift starts in chunk 20 and the shift ends in chunk 30
    start = centroids(stream, 0, 4)
    shift = [np.linalg.norm(centroids(stream, i, 4) - start, axis=1) for i in range(N_CHUNKS)]
    assert np.max(shift[:21]) < 5
    assert (shift[25] > 5).all()
    np.testing.assert_allclose(shift[25], shift[30] / 2, atol=5)
    np.testing.assert_allclose(shift[30], shift[39], atol=5)


def test_drift_magnitude():
    X, y = make_dataset(n_features=500)
    none, small, large = [make_stream(n_drifts=1, n_novel=0, X=X, y=y, smooth_drift=True, drift_magnitude=m)
                          for m in (0, 1, 2)]
    shift = small.X - none.X
    np.testing.assert_allclose(large.X - none.X, 2 * shift, atol=1e-8)

    # Magnitude 1 -- shift by the mean distance between the centroids of the 4 used classes
    distances = [100 * (b - a) * np.sqrt(500) for a in range(4) for b in range(a + 1, 4)]
    np.testing.assert_allclose(np.linalg.norm(shift[-CHUNK_SIZE:], axis=1), np.mean(distances), rtol=0.15)

def test_n_drifting_classes():
    X, y = make_dataset()
    stream = make_stream(n_drifts=1, n_novel=0, X=X, y=y, smooth_drift=True, n_drifting_classes=1)
    shift = np.linalg.norm(centroids(stream, 39, 4) - centroids(stream, 0, 4), axis=1)
    assert np.sum(shift > 5) == 1

@pytest.mark.parametrize('n_classes', [4, 5])
def test_force_overlap_swaps_pairs(n_classes):
    X, y = make_dataset()
    stream = make_stream(n_drifts=1, n_novel=0, n_classes=n_classes, X=X, y=y,
                         smooth_drift=True, force_overlap=True)
    before, halfway, after = [centroids(stream, i, n_classes) for i in (0, 25, 39)]
    place = np.round(after[:, 0] / 100).astype(int)

    # Classes exchanged places in pairs
    np.testing.assert_array_equal(place[place], np.arange(n_classes))
    assert np.sum(place == np.arange(n_classes)) == n_classes % 2
    np.testing.assert_allclose(after, before[place], atol=2)
    # Both classes of a pair are in the same place halfway through
    np.testing.assert_allclose(halfway, halfway[place], atol=2)

@pytest.mark.parametrize('force_overlap', [False, True])
def test_no_nan_for_consecutive_drifts(force_overlap):
    # Regression test (fixed in 1.1.1): a drift in every chunk
    stream = make_stream(n_drifts=N_CHUNKS, n_novel=0, smooth_drift=True, force_overlap=force_overlap)
    assert (np.diff(stream.get_drift_gt()) == 1).all()
    assert np.isfinite(stream.X).all()


# Invalid parameters
@pytest.mark.parametrize('params', [
    dict(weights=[0.5, 0.5]),
    dict(n_drifting_classes=0),
    dict(n_drifting_classes=5),
    dict(force_overlap=True),
    dict(force_overlap=True, smooth_drift=True, n_drifting_classes=1),
    dict(X=np.zeros((10, 2))),
    dict(y=np.zeros(10)),
])
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        make_stream(**params)

def test_too_few_classes_in_dataset():
    X, y = make_dataset(n_classes=6)
    make_stream(X=X, y=y, smooth_drift=True)
    with pytest.raises(ValueError):
        make_stream(X=X, y=y, smooth_drift=False)
