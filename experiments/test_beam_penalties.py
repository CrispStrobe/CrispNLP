"""Small regression cases for the Arabic ranker cost and count encodings."""
import struct
import unittest

import numpy as np

from tune_word_beam import DIM, penalize, prune


class BeamPenalties(unittest.TestCase):
    def test_edit_costs(self):
        weights = np.arange(DIM, dtype=float)
        chosen = penalize(weights, .5, -.25)
        for internal, final in [(0, 0), (1, 0), (0, 1), (2, 1)]:
            row = np.zeros(DIM)
            row[2:4] = internal+final, final
            self.assertEqual(row @ (chosen-weights), -.5*internal+.25*final)
        np.testing.assert_array_equal(weights, np.arange(DIM))

    def test_pruning(self):
        # Put the small counts in the first bucket and escaped counts in the last.
        def table(header, small):
            out = header+struct.pack("<4sI", b"CWB1", len(small)+2)+bytes(8*DIM)
            out += struct.pack("<I", len(small))
            for n in small:
                out += n.to_bytes(6, "little")+bytes([n])
            out += bytes(4*65534)+struct.pack("<I", 2)
            for n in (255, 70000):
                out += n.to_bytes(6, "little")+struct.pack("<BI", 255, n)
            return out

        for header in (b"", b"CWR1"+bytes(55)):
            raw = table(header, (3, 11, 12, 254))
            self.assertEqual(prune(raw, header), (table(header, (12, 254)), 4))
            with self.assertRaises(ValueError):
                prune(raw+b"x", header)


if __name__ == "__main__":
    unittest.main()
