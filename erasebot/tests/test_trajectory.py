import importlib
import sys
import time
from pathlib import Path
import unittest
import random

TESTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = TESTS_DIR.parent
for p in (str(TESTS_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from erasebot.trajectory.erase_path import (
    dirty_cells,
    dist_matrix,
    order_length,
    order_turn_cost,
    plan_erase_path,
)

GRID_MODULES = {
    "supereasy": "supereasy_grid",
    "easy": "easy_grid",
    "medium": "medium_grid",
    "hard": "hard_grid",
    "crazyhard": "crazyhard_grid",
}


def path_length(path):
    if len(path) <= 1:
        return 0.0
    distance = dist_matrix(path)
    return order_length(list(range(len(path))), distance)


def path_bends(path):
    return sum(
        1
        for i in range(1, len(path) - 1)
        if order_turn_cost([i - 1, i, i + 1], path) > 1e-6
    )


def path_turn_cost(path):
    return order_turn_cost(list(range(len(path))), path)


def print_path_grid(name, grid, path, total_len=None, elapsed_ms=None):
    print(f"\n{name} --- PATH:{path}")
    if total_len is not None and elapsed_ms is not None:
        print(
            f"--- Length: {total_len:.2f} cells | Bends: {path_bends(path)}"
            f" | Turn cost: {path_turn_cost(path):.2f}"
            f" | Planning time: {elapsed_ms:.2f} ms"
        )
    if not path:
        print("No dirty cells to erase.")
        return

    width = max(2, len(str(len(path))))
    print("--- Visit order grid (rows = y, cols = x, . = clean cell):")
    print(" " * 5 + " ".join(f"{x:>{width}}" for x in range(len(grid[0]))))
    print("---+-" + "-" * (len(grid[0]) * (width + 1) - 1))

    visit_order = {point: index for index, point in enumerate(path, start=1)}
    for y, row in enumerate(grid):
        cells = [
            f"{visit_order[(x, y)]:>{width}}"
            if (x, y) in visit_order
            else f"{'.':>{width}}"
            for x in range(len(row))
        ]
        print(f"{y:>2} | " + " ".join(cells))


def run_selected_grid(difficulty):
    module = importlib.import_module(GRID_MODULES[difficulty])
    grid = module.grid
    t0 = time.perf_counter()
    path = plan_erase_path(grid)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_len = path_length(path)
    print_path_grid(difficulty, grid, path, total_len, elapsed_ms)


def run_benchmark():
    print(
        f"\n{'Difficulty':<10} {'Cells':>6} {'Distance-only':>31}"
        f" {'Turn-aware':>31}"
    )
    print(
        f"{'':10} {'':6} {'Length':>8} {'Bends':>6} {'TurnCost':>8} {'ms':>7}"
        f" {'Length':>8} {'Bends':>6} {'TurnCost':>8} {'ms':>7}"
    )
    print("-" * 92)
    for difficulty in GRID_MODULES:
        grid = importlib.import_module(GRID_MODULES[difficulty]).grid
        t0 = time.perf_counter()
        distance_path = plan_erase_path(grid, turn_penalty=0)
        distance_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        turn_path = plan_erase_path(grid)
        turn_ms = (time.perf_counter() - t1) * 1000.0
        print(
            f"{difficulty:<10} {len(turn_path):>6}"
            f" {path_length(distance_path):>8.2f} {path_bends(distance_path):>6}"
            f" {path_turn_cost(distance_path):>8.2f} {distance_ms:>7.2f}"
            f" {path_length(turn_path):>8.2f} {path_bends(turn_path):>6}"
            f" {path_turn_cost(turn_path):>8.2f}"
            f" {turn_ms:>7.2f}"
        )


class TrajectoryTests(unittest.TestCase):
    def test_empty_and_single(self):
        self.assertEqual(plan_erase_path([]), [])
        self.assertEqual(plan_erase_path([[0, 0], [0, 0]]), [])
        self.assertEqual(plan_erase_path([[0, 0], [0, 0]], start=(0, 0)), [])
        self.assertEqual(plan_erase_path([[0, 1], [0, 0]]), [(1, 0)])

    def test_basic_grid_contains_every_dirty_cell_once(self):
        grid = [
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 1],
            [1, 0, 0, 0, 0],
        ]
        expected = {(1, 0), (2, 0), (2, 1), (3, 1), (4, 1), (0, 2)}
        path = plan_erase_path(grid)

        self.assertEqual(len(path), len(expected))
        self.assertEqual(set(path), expected)

    def test_fixed_start_is_first(self):
        grid = [
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 1],
            [1, 0, 0, 0, 0],
        ]
        path = plan_erase_path(grid, start=(0, 2))

        self.assertEqual(path[0], (0, 2))
        self.assertEqual(set(path), {(1, 0), (2, 0), (2, 1), (3, 1), (4, 1), (0, 2)})

    def test_fixed_start_outside_grid_is_still_validated_as_a_point(self):
        path = plan_erase_path([[1, 1]], start=(5, 5))

        self.assertEqual(path[0], (5, 5))
        self.assertEqual(set(path), {(5, 5), (0, 0), (1, 0)})

    def test_large_grid_keeps_all_dirty_cells(self):
        grid = [[1 if (i + j) % 3 else 0 for i in range(12)] for j in range(8)]
        expected = set(dirty_cells(grid))
        path = plan_erase_path(grid)

        self.assertEqual(len(path), len(expected))
        self.assertEqual(set(path), expected)

    def test_distance_helpers(self):
        points = [(0, 0), (3, 4)]
        distance = dist_matrix(points)

        self.assertEqual(distance[0][1], 5.0)
        self.assertEqual(order_length([0, 1], distance), 5.0)

    def test_difficulty_grids_visit_every_dirty_cell_once(self):
        cases = [
            ("supereasy", 0, 12),
            ("easy", 1, 12),
            ("medium", 13, 50),
            ("hard", 51, 120),
            ("crazyhard", 121, None),
        ]
        for difficulty, min_dirty, max_dirty in cases:
            with self.subTest(difficulty=difficulty):
                grid = importlib.import_module(GRID_MODULES[difficulty]).grid
                expected = set(dirty_cells(grid))
                self.assertGreaterEqual(len(expected), min_dirty)
                if max_dirty is not None:
                    self.assertLessEqual(len(expected), max_dirty)

                path = plan_erase_path(grid)
                self.assertEqual(len(path), len(expected))
                self.assertEqual(set(path), expected)

    def test_turn_penalty_reduces_bends_on_dense_grids(self):
        for difficulty in ("hard", "crazyhard"):
            with self.subTest(difficulty=difficulty):
                grid = importlib.import_module(GRID_MODULES[difficulty]).grid
                distance_path = plan_erase_path(grid, turn_penalty=0)
                smooth_path = plan_erase_path(grid)

                self.assertEqual(set(smooth_path), set(dirty_cells(grid)))
                self.assertLess(path_bends(smooth_path), path_bends(distance_path))

    def test_random_grids_fuzz(self):
        rng = random.Random(42)
        densities = [0.0, 0.05, 0.2, 0.5, 0.85]

        for trial in range(40):
            width = rng.randint(3, 22)
            height = rng.randint(3, 22)
            density = densities[trial % len(densities)]
            grid = [
                [1 if rng.random() < density else 0 for _ in range(width)]
                for _ in range(height)
            ]
            expected = set(dirty_cells(grid))

            use_start = (trial % 2 == 1)
            start = (rng.randint(0, width - 1), rng.randint(0, height - 1)) if use_start else None

            t0 = time.perf_counter()
            path = plan_erase_path(grid, start=start)
            elapsed = time.perf_counter() - t0

            if not expected:
                self.assertEqual(path, [])
            elif start is not None:
                expected_with_start = expected | {start}
                self.assertEqual(path[0], start)
                self.assertEqual(len(path), len(expected_with_start))
                self.assertEqual(set(path), expected_with_start)
            else:
                self.assertEqual(len(path), len(expected))
                self.assertEqual(set(path), expected)

            # Ensure bounded planning time even on dense large random grids
            self.assertLess(elapsed, 0.6, f"Trial {trial} ({width}x{height}) took too long: {elapsed:.3f}s")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in GRID_MODULES:
        run_selected_grid(sys.argv[1])
    elif len(sys.argv) == 2 and sys.argv[1] == "benchmark":
        run_benchmark()
    elif len(sys.argv) == 1:
        unittest.main()
    elif len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help"):
        print("Usage: python3 tests/test_trajectory.py [supereasy|easy|medium|hard|crazyhard|benchmark]")
    else:
        raise SystemExit("Choose a grid difficulty: supereasy, easy, medium, hard, crazyhard, or benchmark")