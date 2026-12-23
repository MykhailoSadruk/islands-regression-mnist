# Counting islands

The script counts islands on an M x N map, where 1 is land and 0 is ocean. It reads the map from standard input and prints one number.

The script has no dependencies. Python 3.11 or newer is enough. Only the tests need `pytest`.

## Run

From this directory, on Linux, macOS or Git Bash:

    printf '3 4\n0 0 0 1\n0 0 1 1\n0 1 0 1\n' | python islands.py

In PowerShell:

    "3 4`n0 0 0 1`n0 0 1 1`n0 1 0 1" | python islands.py

Expected output: `2`.

The first line is `M N` (rows, columns), followed by the matrix.

## Check

    python -m pip install -r requirements.txt
    python -m pytest -v

The tests cover the three task examples, empty and non-square maps, diagonal contact, a 1000 x 1000 island, an unchanged input grid, and every kind of invalid input.

## How a result is calculated

The script scans every cell. An unvisited land cell is a new island, and a breadth-first search marks the rest of it, so it is counted once.

| Rule | What happens |
| --- | --- |
| Neighbors | Only the four sides connect land. Example 2 of the task shows it: three diagonal cells give 3 islands, not 1. |
| Large islands | The search uses a queue, not recursion, so it does not hit the recursion limit. |
| Input grid | It is not modified. Visited cells are kept in a separate matrix. |
| Empty map | The answer is 0. |
| Invalid input | Wrong sizes, a non-integer, or a value other than 0 and 1 prints an error to stderr and exits with code 1. |

## Complexity

Time is O(M * N): each cell is processed a constant number of times. It cannot be asymptotically faster, because every cell has to be read. Memory is O(M * N) for the visited matrix.
