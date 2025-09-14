import cv2
import numpy as np
import pytesseract

# Explicitly set the path to the Tesseract executable
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

class ShapeSuduko:
    def __init__(self):
        # Define shape mappings
        self.SHAPE_MAP = {
            "square":    1,  # Red
            "circle":    2,  # Green
            "star":      3,  # Purple
            "triangle":  4,  # Blue
            "plus":      5,  # Blue
            "empty":     0,
            "question":  9   # For '?'
        }
        # Grid size (adjust if needed)
        self.rows = 5
        self.cols = 5

    def check_question_mark(self, cell):
        """
        1) Convert entire cell to grayscale & invert.
        2) Scale up for better OCR detection.
        3) Use Tesseract with a whitelist of just '?'.
        4) Return 'question' if found, otherwise 'empty'.
        """
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
        inverted = cv2.bitwise_not(gray)

        # Scale up the image so Tesseract sees a bigger character
        scale_factor = 2.0
        new_w = int(cell.shape[1] * scale_factor)
        new_h = int(cell.shape[0] * scale_factor)
        resized = cv2.resize(inverted, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        # Tesseract config: treat image as a single text line, only '?' is allowed
        config = "--psm 7 --oem 3 -c tessedit_char_whitelist=?"
        text = pytesseract.image_to_string(resized, config=config)

        if "?" in text:
            return "question"
        return "empty"

    def detect_shape_in_cell(self, cell):
        """
        1) Morphological cleanup
        2) Find largest contour
        3) Check color (red/green/purple/blue/black)
        4) If black => question mark check
        5) If no match => fallback to OCR check for '?'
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
            # No contour => check the entire cell for '?'
            return self.check_question_mark(cell)

        # Pick the largest contour
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        cell_h, cell_w = cell.shape[:2]
        cell_area = cell_h * cell_w

        # If too small => might be noise => check for '?'
        if area < 0.05 * cell_area:
            return self.check_question_mark(cell)

        # --- (D) Color Detection ---
        x, y, w, h = cv2.boundingRect(cnt)
        shape_roi = cell[y:y+h, x:x+w]
        b_avg, g_avg, r_avg, _ = cv2.mean(shape_roi)

        # Tweak these thresholds if needed
        is_red    = (r_avg > 120 and r_avg > g_avg and r_avg > b_avg)
        is_green  = (g_avg > 120 and g_avg > r_avg and g_avg > b_avg)
        is_purple = (r_avg > 90 and b_avg > 90 and (r_avg - g_avg) > 10)
        is_blue   = (b_avg > 120 and b_avg > r_avg and b_avg > g_avg)
        # "Black" => if all channels are quite low
        is_black  = (r_avg < 60 and g_avg < 60 and b_avg < 60)

        if is_red:
            return "square"
        elif is_green:
            return "circle"
        elif is_purple:
            return "star"
        elif is_blue:
            # Distinguish triangle vs plus
            approx = cv2.approxPolyDP(cnt, 0.04 * cv2.arcLength(cnt, True), True)
            sides = len(approx)
            if sides == 3:
                return "triangle"
            else:
                return "plus"
        elif is_black:
            # Probably a question mark => double-check with OCR
            result = self.check_question_mark(cell)
            return result  # "question" or "empty"
        else:
            # If no color matched => final fallback to OCR
            return self.check_question_mark(cell)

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
                y1, y2 = r * cell_h, (r + 1) * cell_h
                x1, x2 = c * cell_w, (c + 1) * cell_w
                cell = image[y1:y2, x1:x2]

                shape_name = self.detect_shape_in_cell(cell)
                grid[r][c] = self.SHAPE_MAP.get(shape_name, 0)

        return grid

if __name__ == "__main__":
    image_path = "shapetest3.png"  # Replace with your puzzle image path
    shape_suduko = ShapeSuduko()
    grid = shape_suduko.extract_grid(image_path)
    print("Extracted Grid:")
    print(grid)
