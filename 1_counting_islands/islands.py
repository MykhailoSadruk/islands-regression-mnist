"""Count islands on a binary map.

Reads the map from standard input and prints the number of islands:

    M N
    <M rows of N values, 1 is land and 0 is ocean>
"""

import sys
from collections import deque

Grid = list[list[int]]

# Only the four sides connect land. Example 2 of the task has three diagonal
# cells and expects 3 islands, so diagonal contact does not count.
NEIGHBOR_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def count_islands(grid: Grid) -> int:
    """Return the number of 4-connected groups of ones in a rectangular grid.

    Every unvisited land cell starts a breadth-first search that marks its
    whole island. The input grid is not modified.

    Time: O(M * N), each cell is processed a constant number of times.
    Memory: O(M * N) for the visited matrix.
    """
    if not grid or not grid[0]:
        return 0

    rows, cols = len(grid), len(grid[0])
    visited = [[False] * cols for _ in range(rows)]
    islands = 0

    for start_row in range(rows):
        for start_col in range(cols):
            if grid[start_row][start_col] != 1 or visited[start_row][start_col]:
                continue

            islands += 1
            visited[start_row][start_col] = True
            queue = deque([(start_row, start_col)])

            while queue:
                row, col = queue.popleft()
                for row_offset, col_offset in NEIGHBOR_OFFSETS:
                    next_row, next_col = row + row_offset, col + col_offset
                    if (
                        0 <= next_row < rows
                        and 0 <= next_col < cols
                        and grid[next_row][next_col] == 1
                        and not visited[next_row][next_col]
                    ):
                        # Mark on enqueue: marking on dequeue would let several
                        # neighbors add the same cell to the queue.
                        visited[next_row][next_col] = True
                        queue.append((next_row, next_col))

    return islands


def parse_grid(text: str) -> Grid:
    """Parse "M N" followed by M rows of N values into a grid.

    Blank lines are ignored.

    Raises:
        ValueError: if the sizes are missing or negative, the matrix does not
            match them, or a value is not 0 or 1.
    """
    lines = [line.split() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("input is empty, expected 'M N' on the first line")

    try:
        numbers = [[int(token) for token in line] for line in lines]
    except ValueError as error:
        raise ValueError(f"input must contain only integers: {error}") from error

    size, grid = numbers[0], numbers[1:]
    if len(size) != 2:
        raise ValueError(f"first line must be 'M N', got {len(size)} value(s)")

    rows, cols = size
    if rows < 0 or cols < 0:
        raise ValueError(f"sizes must not be negative, got {rows} {cols}")
    if cols == 0 and not grid:
        # Rows of zero width are blank lines, which were dropped above.
        return [[] for _ in range(rows)]
    if len(grid) != rows:
        raise ValueError(f"expected {rows} row(s), got {len(grid)}")

    for index, row in enumerate(grid, start=1):
        if len(row) != cols:
            raise ValueError(f"row {index}: expected {cols} value(s), got {len(row)}")
        for value in row:
            if value not in (0, 1):
                raise ValueError(f"row {index}: values must be 0 or 1, got {value}")

    return grid


def main() -> None:
    """Read a map from stdin and print the number of islands."""
    try:
        grid = parse_grid(sys.stdin.read())
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
    print(count_islands(grid))


if __name__ == "__main__":
    main()
