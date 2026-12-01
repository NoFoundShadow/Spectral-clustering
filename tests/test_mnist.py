import gzip
import struct

import numpy as np
import pytest

from spectral_clustering.mnist import (
    IMAGE_MAGIC,
    LABEL_MAGIC,
    parse_idx,
    pool2x2_mean,
    preprocess,
    read_idx_gz,
)


def _idx_bytes(array, magic):
    array = np.asarray(array, dtype=np.uint8)
    return struct.pack(f">I{array.ndim}I", magic, *array.shape) + array.tobytes()


def test_parse_idx_images_and_labels():
    images = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    labels = np.array([7, 3], dtype=np.uint8)

    parsed = parse_idx(_idx_bytes(images, IMAGE_MAGIC), IMAGE_MAGIC)
    assert parsed.dtype == np.uint8
    np.testing.assert_array_equal(parsed, images)
    np.testing.assert_array_equal(parse_idx(_idx_bytes(labels, LABEL_MAGIC), LABEL_MAGIC), labels)


def test_parse_idx_rejects_bad_input():
    images = np.zeros((2, 3, 4), dtype=np.uint8)
    data = _idx_bytes(images, IMAGE_MAGIC)
    with pytest.raises(ValueError, match="magic"):
        parse_idx(data, LABEL_MAGIC)
    with pytest.raises(ValueError, match="byte"):
        parse_idx(data[:-1], IMAGE_MAGIC)
    float_type = data[:2] + b"\x0d" + data[3:]
    with pytest.raises(ValueError, match="uint8"):
        parse_idx(float_type)


def test_read_idx_gz(tmp_path):
    labels = np.array([1, 2, 3], dtype=np.uint8)
    path = tmp_path / "labels.gz"
    with gzip.open(path, "wb") as f:
        f.write(_idx_bytes(labels, LABEL_MAGIC))
    np.testing.assert_array_equal(read_idx_gz(path, LABEL_MAGIC), labels)


def test_pool2x2_mean_known_values():
    image = np.array(
        [
            [0, 2, 4, 4],
            [2, 4, 8, 0],
            [1, 1, 0, 0],
            [1, 1, 0, 6],
        ],
        dtype=np.float32,
    )[None]
    expected = np.array([[2.0, 4.0], [1.0, 1.5]], dtype=np.float32)[None]

    pooled = pool2x2_mean(image)
    assert pooled.dtype == np.float32
    np.testing.assert_array_equal(pooled, expected)


def test_pool2x2_mean_rejects_odd_size():
    with pytest.raises(ValueError):
        pool2x2_mean(np.zeros((1, 3, 4)))


def test_preprocess_shapes_and_dtypes():
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(80, 28, 28), dtype=np.uint8)

    Z_pool, Z_pca, pca = preprocess(images, n_components=10)

    assert Z_pool.shape == (80, 196) and Z_pool.dtype == np.float32
    assert Z_pca.shape == (80, 10) and Z_pca.dtype == np.float32
    assert 0.0 <= Z_pool.min() and Z_pool.max() <= 1.0
    assert pca.explained_variance_ratio_.shape == (10,)
    np.testing.assert_allclose(Z_pca.mean(axis=0), 0.0, atol=1e-4)


def test_preprocess_requires_uint8():
    with pytest.raises(ValueError, match="uint8"):
        preprocess(np.zeros((5, 28, 28), dtype=np.float32), n_components=2)
