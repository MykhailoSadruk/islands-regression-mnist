"""Tests for island counting and input parsing."""

from copy import deepcopy

import pytest

from islands import count_islands, parse_grid


@pytest.mark.parametrize(
    ("grid", "expected"),
    [
        pytest.param([[0, 1, 0], [0, 0, 0], [0, 1, 1]], 2, id="task-example-1"),
        pytest.param([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], 3, id="task-example-2"),
        pytest.param([[0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1]], 2, id="task-example-3"),
        pytest.param([], 0, id="no-rows"),
        pytest.param([[]], 0, id="empty-row"),
        pytest.param([[0, 0], [0, 0]], 0, id="all-ocean"),
        pytest.param([[1, 1], [1, 1]], 1, id="all-land"),
        pytest.param([[1]], 1, id="single-land-cell"),
        pytest.param([[0]], 0, id="single-ocean-cell"),
        pytest.param([[1, 0, 1, 1]], 2, id="single-row"),
        pytest.param([[1], [0], [1], [1]], 2, id="single-column"),
        pytest.param([[1, 0, 1], [0, 1, 0], [1, 0, 1]], 5, id="checkerboard"),
        # The arms meet only in the last row, so a search that looks just right
        # and down from the first cell would report two islands.
        pytest.param([[1, 0, 1], [1, 0, 1], [1, 1, 1]], 1, id="u-shape"),
    ],
)
def test_count_islands(grid: list[list[int]], expected: int) -> None:
    assert count_islands(grid) == expected


def test_large_island_does_not_hit_recursion_limit() -> None:
    grid = [[1] * 1000 for _ in range(1000)]
    assert count_islands(grid) == 1


def test_input_grid_is_not_modified() -> None:
    grid = [[0, 1, 0], [0, 0, 0], [0, 1, 1]]
    original = deepcopy(grid)
    count_islands(grid)
    assert grid == original


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("2 3\n0 1 0\n1 1 0\n", [[0, 1, 0], [1, 1, 0]], id="valid"),
        pytest.param("\n2 2\n\n0 1\n\n1 0\n\n", [[0, 1], [1, 0]], id="blank-lines"),
        pytest.param("0 0\n", [], id="zero-size"),
        pytest.param("2 0\n", [[], []], id="zero-columns"),
    ],
)
def test_parse_grid(text: str, expected: list[list[int]]) -> None:
    assert parse_grid(text) == expected


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param("", "input is empty", id="empty-input"),
        pytest.param("3\n", "first line must be", id="one-size"),
        pytest.param("-1 2\n", "must not be negative", id="negative-size"),
        pytest.param("2 2\n0 1\n", "expected 2 row", id="missing-row"),
        pytest.param("1 2\n0 1\n1 0\n", "expected 1 row", id="extra-row"),
        pytest.param("1 2\n0 1 1\n", "expected 2 value", id="wrong-row-length"),
        pytest.param("1 2\n0 5\n", "must be 0 or 1", id="value-not-binary"),
        pytest.param("1 2\n0 x\n", "only integers", id="not-a-number"),
    ],
)
def test_parse_grid_rejects_invalid_input(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_grid(text)
