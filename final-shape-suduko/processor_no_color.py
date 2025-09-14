import time
from PIL import ImageGrab
import cv2
import numpy as np
from grid_no_color import GridNoColor  # your non‑color grid detector
from solver import Solver           # your solver class

# A subclass that adds a method to extract the grid from a cv2 image directly.
class GridFromCVNoColor(GridNoColor):
    def extract_grid_from_cv(self, cv_image):
        """
        Processes an OpenCV image (cv_image) of the puzzle and returns a 5x5 grid.
        """
        height, width, _ = cv_image.shape
        cell_h = height // self.rows
        cell_w = width // self.cols

        grid = np.zeros((self.rows, self.cols), dtype=int)
        for r in range(self.rows):
            for c in range(self.cols):
                y1, y2 = r * cell_h, (r + 1) * cell_h
                x1, x2 = c * cell_w, (c + 1) * cell_w
                cell = cv_image[y1:y2, x1:x2]
                shape_name = self.detect_shape_in_cell(cell)
                grid[r][c] = self.SHAPE_MAP.get(shape_name, 0)
        return grid

class ScreenshotProcessorNoColor:
    def __init__(self, poll_interval=0.5):
        """
        poll_interval: seconds between clipboard checks.
        """
        self.poll_interval = poll_interval
        # Use our subclass that processes cv images directly using non‑color detection.
        self.grid_processor = GridFromCVNoColor()

    def wait_for_screenshot(self):
        """
        Polls the clipboard until an image is found.
        Returns the OpenCV image (BGR).
        """
        print("Waiting for a screenshot in the clipboard...")
        while True:
            img = ImageGrab.grabclipboard()
            if img is not None:
                # Convert the PIL image to an OpenCV BGR image.
                cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                print("Screenshot detected!")
                return cv_img
            time.sleep(self.poll_interval)

    def process_screenshot(self):
        """
        Waits for a screenshot, processes it to extract the grid,
        solves the puzzle, and prints the missing shape.
        """
        cv_img = self.wait_for_screenshot()
        print("Processing screenshot...")
        grid = self.grid_processor.extract_grid_from_cv(cv_img)
        print("Extracted Grid:")
        self.print_grid_with_symbols(grid)

        solver = Solver(grid)
        missing_shape = solver.solve_and_get_missing_shape()

        print("Solved Grid:")
        self.print_grid_with_symbols(solver.grid)
        print("Missing shape:", missing_shape)
    
    def print_grid_with_symbols(self, grid):
        # Define a mapping from grid numbers to symbols.
        symbol_map = {
            1: "■",    # square
            2: "●",    # circle
            3: "★",    # star
            4: "▲",    # triangle
            5: "+",    # plus
            9: "?",    # question mark
            0: " "     # empty
        }
    
        for row in grid:
            row_symbols = " ".join(symbol_map.get(cell, " ") for cell in row)
            print(row_symbols)

if __name__ == "__main__":
    processor = ScreenshotProcessorNoColor(poll_interval=0.5)
    while True:
        processor.process_screenshot()
