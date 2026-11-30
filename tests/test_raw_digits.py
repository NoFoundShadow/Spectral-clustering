import numpy as np
import pytest

from spectral_clustering.raw_digits import (
    block_count,
    parse_orig_lines,
    parse_processed,
)


def _orig_text(bitmaps, labels, ndigit=None):
    height, width = bitmaps.shape[1:]
    lines = [
        "BU handwritten digit database: test",
        "Test file",
        "",
        f"entwidth = {width}",
        f"entheight = {height}",
        f"ndigit = {len(labels) if ndigit is None else ndigit}",
    ]
    for bitmap, label in zip(bitmaps, labels):
        lines += ["".join(str(v) for v in row) for row in bitmap]
        lines.append(f" {label}")
    return lines


def test_block_count_known_values():
    bitmap = np.zeros((8, 8), dtype=np.uint8)
    bitmap[:4, :4] = 1  # khối toàn 1
    bitmap[4, 4] = bitmap[5, 6] = bitmap[7, 7] = 1  # 3 pixel ở khối dưới phải
    bitmap[0, 5] = 1  # 1 pixel ở khối trên phải
    counts = block_count(bitmap[None])
    np.testing.assert_array_equal(counts[0], [[16, 1], [0, 3]])


def test_block_count_full_and_empty_32x32():
    ones = np.ones((1, 32, 32), dtype=np.uint8)
    zeros = np.zeros((1, 32, 32), dtype=np.uint8)
    assert block_count(ones).shape == (1, 8, 8)
    assert (block_count(ones) == 16).all()
    assert (block_count(zeros) == 0).all()


def test_block_count_rejects_bad_size_and_values():
    with pytest.raises(ValueError, match="chia hết"):
        block_count(np.zeros((1, 30, 32), dtype=np.uint8))
    with pytest.raises(ValueError, match="nhị phân"):
        block_count(np.full((1, 8, 8), 2, dtype=np.uint8))


def test_parse_orig_lines_roundtrip():
    rng = np.random.default_rng(0)
    bitmaps = rng.integers(0, 2, size=(2, 8, 8), dtype=np.uint8)
    bitmaps_out, labels_out = parse_orig_lines(_orig_text(bitmaps, [3, 7]))
    np.testing.assert_array_equal(bitmaps_out, bitmaps)
    np.testing.assert_array_equal(labels_out, [3, 7])


def test_parse_orig_lines_rejects_bad_format():
    bitmaps = np.zeros((2, 8, 8), dtype=np.uint8)
    with pytest.raises(ValueError, match="ndigit"):
        parse_orig_lines(_orig_text(bitmaps, [0, 1], ndigit=3))
    lines = _orig_text(bitmaps, [0, 1])
    lines[7] = "0000000x"
    with pytest.raises(ValueError, match="'0'/'1'"):
        parse_orig_lines(lines)
    lines = _orig_text(bitmaps, [0, 1])
    lines[6 + 8] = " a"
    with pytest.raises(ValueError, match="nhãn"):
        parse_orig_lines(lines)


def test_parse_processed(tmp_path):
    row = list(range(16)) * 4
    path = tmp_path / "sample.tes"
    path.write_text(",".join(map(str, row + [5])) + "\n", encoding="ascii")
    X, y = parse_processed(path)
    assert X.shape == (1, 64)
    np.testing.assert_array_equal(X[0], row)
    np.testing.assert_array_equal(y, [5])
    path.write_text("1,2,3\n", encoding="ascii")
    with pytest.raises(ValueError, match="65"):
        parse_processed(path)
