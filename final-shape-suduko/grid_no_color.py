import cv2
import numpy as np
import pytesseract

# Set path to Tesseract executable
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

class GridNoColor:
    def __init__(self):
        # Define shape mappings
        self.SHAPE_MAP = {
            "square":    1,   # e.g., a square
            "circle":    2,   # e.g., a circle
            "star":      3,   # e.g., a star
            "triangle":  4,   # e.g., a triangle
            "plus":      5,   # e.g., a plus sign
            "empty":     0,
            "question":  9    # For '?'
        }
        # Grid size (adjust if needed)
        self.rows = 5
        self.cols = 5

    def check_question_mark(self, cell):
        """
        Convert the entire cell to grayscale and invert it,
        scale up for better OCR detection, and use Tesseract (whitelisting '?')
        to determine if the cell contains a question mark.
        """
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
        inverted = cv2.bitwise_not(gray)
        scale_factor = 2.0
        new_w = int(cell.shape[1] * scale_factor)
        new_h = int(cell.shape[0] * scale_factor)
        resized = cv2.resize(inverted, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        config = "--psm 7 --oem 3 -c tessedit_char_whitelist=?"
        text = pytesseract.image_to_string(resized, config=config)
        if "?" in text:
            return "question"
        return "empty"

    def detect_shape_by_geometry(self, contour):
        """
        Use geometric properties to classify the shape.
        This method does not use color at all.
        """
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return "empty"
        # Circularity: 1 for perfect circle; lower for others.
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        # Approximate the contour to a polygon
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        n = len(approx)
        # Bounding rectangle for aspect ratio
        x, y, w, h = cv2.boundingRect(contour)
        ar = float(w) / h
        # Convexity: compare area to its convex hull area.
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        convex_ratio = area / hull_area if hull_area != 0 else 1

        # Heuristics:
        if n == 3:
            return "triangle"
        elif n == 4:
            # If the bounding box is nearly square, classify as "square"
            if 0.9 < ar < 1.1:
                return "square"
            else:
                # Otherwise, it might be a cross/plus shape
                return "plus"
        elif n > 4:
            # If the shape is very round, use circularity to decide.
            if circularity > 0.8:
                return "circle"
            # If the shape is concave (low convexity ratio), it may be a star.
            if convex_ratio < 0.7:
                return "star"
            # Otherwise, default to plus.
            return "plus"
        else:
            return "empty"

    def detect_shape_in_cell(self, cell):
        """
        Process the given cell image:
          1) Apply morphological cleanup and thresholding.
          2) Find the largest contour.
          3) If no significant contour is found, check for a question mark.
          4) Otherwise, classify the shape based on geometry.
        """
        # --- (A) Morphological Cleanup ---
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        gray = cv2.medianBlur(gray, 3)
        gray = cv2.erode(gray, kernel, iterations=1)
        gray = cv2.dilate(gray, kernel, iterations=1)

        # --- (B) Threshold ---
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

        # --- (C) Find Contours ---
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return self.check_question_mark(cell)

        # Choose the largest contour
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        cell_area = cell.shape[0] * cell.shape[1]
        if area < 0.05 * cell_area:
            return self.check_question_mark(cell)

        # Use geometric analysis to classify the shape
        shape = self.detect_shape_by_geometry(cnt)
        if shape == "empty":
            return self.check_question_mark(cell)
        return shape

    def extract_grid(self, image_path):
        """
        Reads the image from the given file path and splits it into a 5x5 grid.
        Processes each cell using detect_shape_in_cell.
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image from {image_path}")
        height, width = image.shape[:2]
        cell_h = height // self.rows
        cell_w = width // self.cols

        grid = np.zeros((self.rows, self.cols), dtype=int)
        for r in range(self.rows):
            for c in range(self.cols):
                y1, y2 = r * cell_h, (r + 1) * cell_h
                x1, x2 = c * cell_w, (c + 1) * cell_w
                cell = image[y1:y2, x1:x2]
                shape_name = self.detect_shape_in_cell(cell)
                grid[r][c] = self.SHAPE_MAP.get(shape_name, 0)
        return grid

if __name__ == "__main__":
    image_path = "shapetest3.png"  # Replace with your puzzle image path
    grid_detector = GridNoColor()
    grid = grid_detector.extract_grid(image_path)
    print("Extracted Grid:")
    print(grid)
