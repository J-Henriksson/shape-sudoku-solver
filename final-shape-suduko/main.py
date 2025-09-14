from grid import Grid
from solver import Solver

if __name__ == "__main__":

    # 1) Detect the puzzle grid
    image_path = "shapetest3.png"
    grid = Grid()
    unsolved_grid = grid.extract_grid(image_path)

    print("Extracted Grid (0=empty, 9=question, 1..5=shapes):")
    print(unsolved_grid)

    # 2) Solve the puzzle and find the missing shape
    solver = Solver(unsolved_grid)
    missing_shape = solver.solve_and_get_missing_shape()

    # 3) Print results
    if missing_shape:
        print(f"The missing shape is: {missing_shape}")
    else:
        print("No question mark found or no solution.")
    print("Final Solved Grid:")
    print(solver.grid)  
