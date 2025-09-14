class Solver:
    def __init__(self, grid):
        """
        grid: a 5x5 NumPy array with values:
              0 = empty,
              1..5 = known shapes,
              9 = question mark (the cell we need to fill)
        """
        self.grid = grid

        # We'll track only the first question mark here.
        # If you have multiple question marks, store them in a list.
        self.question_mark_pos = None

        # Find the question mark, replace with 0 (empty)
        for r in range(5):
            for c in range(5):
                if self.grid[r][c] == 9:
                    self.question_mark_pos = (r, c)
                    self.grid[r][c] = 0  # treat question mark as empty
                    break  # stop after finding the first question mark

    def solve_and_get_missing_shape(self):
        """
        1) Solve the puzzle with backtracking.
        2) Return the shape that fills the question mark's position.
        """
        if not self.solve_puzzle():
            print("No valid solution found!")
            return None

        # If we found a question mark earlier, check what shape got placed there
        if self.question_mark_pos:
            r, c = self.question_mark_pos
            shape_val = self.grid[r][c]

            # Map shape numbers back to names
            shape_map = {
                1: "square",
                2: "circle",
                3: "star",
                4: "triangle",
                5: "plus"
            }
            return shape_map.get(shape_val, "Unknown")

        # If there was no question mark, there's nothing to return
        return None

    def solve_puzzle(self):
        """
        Backtracking solver for a 5x5 puzzle:
        Each row & column must contain the shapes 1..5 exactly once.
        Modifies self.grid in-place. Returns True if solved, False otherwise.
        """
        # Find next empty cell (value 0)
        empty_pos = self.find_empty()
        if not empty_pos:
            # No empty cells => puzzle is solved
            return True

        row, col = empty_pos
        # Try all shapes from 1 to 5
        for shape in range(1, 6):
            if self.is_valid(row, col, shape):
                self.grid[row][col] = shape

                if self.solve_puzzle():
                    return True

                # Undo if it didn't lead to a solution
                self.grid[row][col] = 0

        # No valid shape found => backtrack
        return False

    def find_empty(self):
        """Return the (row, col) of the first empty cell (0). None if none."""
        for r in range(5):
            for c in range(5):
                if self.grid[r][c] == 0:
                    return (r, c)
        return None

    def is_valid(self, row, col, shape):
        """
        Checks if placing 'shape' in (row, col) is valid:
          - 'shape' not already in that row
          - 'shape' not already in that column
        """
        # Check the row
        if shape in self.grid[row]:
            return False

        # Check the column
        for r_idx in range(5):
            if self.grid[r_idx][col] == shape:
                return False

        return True
