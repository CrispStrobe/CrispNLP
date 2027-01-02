"""Small negative controls for reproducible single-reader training."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from dual_fit import build, shrink
from output_model import parameters
from train_beam_context import digest


class DualFitTests(unittest.TestCase):
    def test_scale(self):
        weights = np.linspace(-1, 1, 15*193, dtype="<f4")
        raw = b"COH1"+weights.tobytes()
        self.assertEqual(shrink(raw, 1.), raw)
        np.testing.assert_array_equal(parameters(shrink(raw, .5)).ravel(), weights/2)
        for strength in (0., .1, float("nan"), 2.):
            with self.assertRaises(ValueError):
                shrink(raw, strength)

    def test_recipe(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for name in ("gru.pt", "gru-fit.json"):
                (folder/name).write_text(name)
            files = {k: digest(folder/k) for k in ("gru.pt", "gru-fit.json")}
            recipe = folder/"recipe"
            dest = folder/"result"

            def run(choice, profile=False):
                selected = {"profile" if profile else "alone": choice}
                recipe.write_text(json.dumps(dict(inputs=files, selected=selected)))
                build(folder, folder/"tool", folder, folder/"sample", recipe, dest, profile=profile)

            for value in ([0, 1], [1, 0], [1.25, 1], [True, 1], [4, False], [4, 2], [-1, 1]):
                with self.assertRaisesRegex(ValueError, "invalid output fit settings"):
                    run(value)
            (folder/"gru.pt").write_text("different")
            with self.assertRaisesRegex(ValueError, "wrong GRU training files"):
                run([4, 1], True)
            self.assertFalse(dest.exists())
            dest.mkdir()
            with self.assertRaises(FileExistsError):
                run([4, 1])


if __name__ == "__main__":
    unittest.main()
