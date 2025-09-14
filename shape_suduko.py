import cv2
import numpy as np
import pytesseract

class ShapeSuduko:
    def __init__(self):
        # Define shape mappings
        self.SHAPE_MAP = {
            "square": 1,     # Red
            "circle": 2,     # Green
            "star": 3,       # Purple
            "triangle": 4,   # Blue
            "plus": 5,       # Blue
            "empty": 0,
            "question": 9    # or any special code for '?'
        }
        # Grid size (adjust if needed)
        self.rows = 5
        self.cols = 5

    def detect_shape_in_cell(self, cell):
        """
        1) Morphological cleanup
        2) Find largest contour
        3) If area < threshold => empty
        4) Else, color detection => shape
        5) If color detection fails, do OCR => question mark?
        """

        # --- (A) Morphological Cleanup ---
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)

        # Optional: reduce noise & grid lines
        # Adjust kernel size or iterations if needed
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        gray = cv2.medianBlur(gray, 3)
        # Erode & dilate to remove thin lines
        gray = cv2.erode(gray, kernel, iterations=1)
        gray = cv2.dilate(gray, kernel, iterations=1)

        # --- (B) Threshold ---
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

        # --- (C) Find Contours ---
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return "empty"

        # Pick the largest contour by area
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        # Heuristic: if area is too small relative to cell size => empty
        cell_h, cell_w = cell.shape[:2]
        cell_area = cell_h * cell_w
        if area < 0.05 * cell_area:
            # If contour is less than 5% of the cell area => treat as empty
            return "empty"

        # --- (D) Color Detection ---
        x, y, w, h = cv2.boundingRect(cnt)
        shape_roi = cell[y:y+h, x:x+w]
        b_avg, g_avg, r_avg, _ = cv2.mean(shape_roi)

        # Adjust these thresholds to your puzzle’s colors
        is_red = (r_avg > 120 and r_avg > g_avg and r_avg > b_avg)
        is_green = (g_avg > 120 and g_avg > r_avg and g_avg > b_avg)
        # Purple typically has both red & blue components
        is_purple = (r_avg > 90 and b_avg > 90 and (r_avg - g_avg) > 10)
        # Blue
        is_blue = (b_avg > 120 and b_avg > r_avg and b_avg > g_avg)

        if is_red:
            return "square"
        elif is_green:
            return "circle"
        elif is_purple:
            return "star"
        elif is_blue:
            # Could be triangle or plus => polygon approximation
            approx = cv2.approxPolyDP(cnt, 0.04 * cv2.arcLength(cnt, True), True)
            sides = len(approx)
            if sides == 3:
                return "triangle"
            else:
                return "plus"
        else:
            # --- (E) OCR Check for Question Mark ---
            # If color detection failed, it might be text
            # Convert ROI to grayscale for OCR
            roi_gray = cv2.cvtColor(shape_roi, cv2.COLOR_BGR2GRAY)
            # Optionally threshold again
            # roi_gray = cv2.threshold(roi_gray, 128, 255, cv2.THRESH_BINARY)[1]

            # pytesseract config:
            # --psm 10 => treat the image as a single character
            # --oem 3  => default engine
            config = "--psm 10 --oem 3"
            text = pytesseract.image_to_string(roi_gray, config=config)

            if "?" in text:
                return "question"

            # If we get here, we couldn’t detect a known shape or question mark
            return "empty"

    def extract_grid(self, image_path):
        # Read puzzle image
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image from {image_path}")

        height, width = image.shape[:2]
        cell_h = height // self.rows
        cell_w = width // self.cols

        # Prepare output grid
        grid = np.zeros((self.rows, self.cols), dtype=int)

        for r in range(self.rows):
            for c in range(self.cols):
                # Crop each cell
                y1, y2 = r * cell_h, (r + 1) * cell_h
                x1, x2 = c * cell_w, (c + 1) * cell_w
                cell = image[y1:y2, x1:x2]

                shape_name = self.detect_shape_in_cell(cell)
                grid[r][c] = self.SHAPE_MAP.get(shape_name, 0)

        return grid

if __name__ == "__main__":
    image_path = "shapetest2.png"  # Replace with your puzzle image path
    shape_suduko = ShapeSuduko()
    grid = shape_suduko.extract_grid(image_path)
    print("Extracted Grid:")
    print(grid)

