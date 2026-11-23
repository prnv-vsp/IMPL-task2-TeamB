import unittest

from erasebot.trajectory.erase_path import (
    dirty_cells,
    dist_matrix,
    order_length,
    plan_erase_path,
)


class TrajectoryTests(unittest.TestCase):
    def test_empty_and_single(self):
        self.assertEqual(plan_erase_path([]), [])
        self.assertEqual(plan_erase_path([[0, 0], [0, 0]]), [])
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


if __name__ == "__main__":
    unittest.main()