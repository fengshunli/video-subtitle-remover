import unittest
import numpy as np
from backend.tools.inpaint_tools import get_inpaint_area_by_mask

class TestSttnCoverage(unittest.TestCase):
    def boxes(self, mask):
        height, width = mask.shape
        h = max(1, min(height, int(width * 3 / 16)))
        boxes = get_inpaint_area_by_mask(width, height, h, mask, cover_tall=True)
        covered = np.zeros(mask.shape, bool)
        for top, bottom, left, right in boxes:
            self.assertEqual(bottom - top, h)
            self.assertTrue(0 <= top < bottom <= height and left == 0 and right == width)
            covered[top:bottom, left:right] = True
        self.assertFalse((mask.astype(bool) & ~covered).any())
        return boxes

    def test_full_portrait(self):
        self.assertEqual(len(self.boxes(np.ones((1280,720),np.uint8))),10)

    def test_full_landscape_and_short_frame(self):
        for h in (180,245,8):
            self.boxes(np.ones((h,640),np.uint8))

    def test_tall_box_at_bottom(self):
        m = np.zeros((641,360),np.uint8)
        m[201:,33:172] = 1
        self.boxes(m)

    def test_two_bands_and_empty(self):
        m = np.zeros((641,360),np.uint8)
        self.assertFalse(self.boxes(m))
        m[10:30,22:300] = m[480:503,30:180] = 1
        self.assertEqual(len(self.boxes(m)),2)

if __name__ == '__main__':
    unittest.main()

