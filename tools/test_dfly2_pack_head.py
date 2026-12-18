"""Cross-check the fn_int4 device layout without using the packer's transpose."""
import unittest
import numpy as np
from dfly2_pack_head import pack_rows


class LayoutTest(unittest.TestCase):
    def test_inverse(self):
        x = np.random.default_rng(42).standard_normal((16, 256)).astype("<f4")
        x[0, :128] = 0
        x[1, 128:] = np.tile(np.arange(-8, 8), 8)
        words, scales = pack_rows(x)
        s = np.frombuffer(scales, "<f2")
        self.assertEqual(len(words), x.size // 2)
        for (c, k), val in np.ndenumerate(x):
            group = (c // 8) * 2 + k // 128
            scale = float(s[group * 8 + c % 8])
            lane = 4 * (c % 8) + (k // 8) % 4
            word = (group * 32 + lane) * 4 + k // 32 % 4
            nib = (k % 8) // 2 + 4 * (k % 2)
            q = ((words[4 * word + nib // 2] >> (4 * (nib % 2))) & 15) - 8
            self.assertLessEqual(abs(float(val) - q * scale), scale * 0.501)

    def test_reject(self):
        for x in (np.zeros((7, 128)), np.zeros((8, 64)), np.full((8, 128), np.nan)):
            with self.assertRaises(ValueError):
                pack_rows(x)


if __name__ == "__main__":
    unittest.main()
