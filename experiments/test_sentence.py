import tempfile
import unittest
from pathlib import Path
import torch

from paired_arabic import paired
from sentence import Sentence
from restore import index
from train_marks import WINDOW, batches, score, tensors
from train_words import batch, sentences, inputs


class TestSentence(unittest.TestCase):
    def test_paired(self):
        r = paired([("aa", [1, 2]), ("b", [0]), ("c", [-100])],
                   [("aa", [1, 3]), ("b", [5]), ("c", [0])],
                   [("aa", [4, 2]), ("b", [5]), ("c", [0])])
        self.assertEqual((r["neither"], r["splice"], r["letter_choice"], r["same_wrong"]), (1, 1, 1, 0))
        with self.assertRaises(ValueError):
            paired([("a", [1])], [("b", [1])], [("a", [1])])

    def test_mask_and_window(self):
        rows = [[("a"*WINDOW, [1]*WINDOW), ("ab", [0, 0]), ("a", [1]), ("a", [-100])]]
        ids = {" ": 1, "a": 2, "b": 3}
        _, (x, y, final) = batches(rows, {"ab"}, ids)
        self.assertEqual(x, [5, 6, 1, 2, 1, 2])
        self.assertEqual(y, [-100, -100, -100, 1, -100, -100])
        self.assertEqual(final, [False, True, False, True, False, True])

        class Bare(torch.nn.Module):
            def forward(self, x, end):
                return torch.zeros(*x.shape, 2)

        stats = score(Bare(), tensors(rows, set(), ids, "cpu"))
        self.assertEqual((stats["words"], stats["internal"], stats["exact"]), (2, 1, 0))

    def test_fixed_context(self):
        model = Sentence(32768, 8, 1, 1).eval()
        one = torch.tensor([[inputs("و", "ar"), inputs("كتاب", "ar")]])
        padded = torch.nn.functional.pad(one, (0, 0, 0, 1))
        two = torch.cat((padded, torch.ones_like(padded)))
        with torch.no_grad():
            torch.testing.assert_close(model(one)[0], model(two)[0, :2], rtol=1e-5, atol=1e-6)

    def test_repeated_lemmas(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "train"
            rows = []
            for form, pos, label in (("amat", "VERB", "amo"), ("amat", "VERB", "amo"),
                                     ("amat", "NOUN", "amat"), ("rosa", "NOUN", "rosa"),
                                     ("rosa", "NOUN", "ros"), ("est", "VERB", "sum"),
                                     ("est", "VERB", "sum")):
                rows.append(f"1\t{form}\t{label}\t{pos}\t_\t_\t0\troot\t_\t_\n\n")
            path.write_text("".join(rows))
            self.assertEqual(index(path, {("est",)}, "la"), (5, {("amat", "VERB"): "amo"}))

    def test_words(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "sample"
            path.write_text("1-2\tab\t_\t_\t_\t_\t_\t_\t_\t_\n"
                            "1\ta\ta\tDET\t_\t_\t2\tdet\t_\t_\n"
                            "2\tb\tb\tNOUN\t_\t_\t0\troot\t_\t_\n")
            rows = list(sentences(path))
            _, y = batch(rows, [{"DET": 1}, {}, {"_": 0}, {}, {"True": 1}, {}], "la", "cpu")
            self.assertEqual(y[0].tolist(), [[1, -100, 0, -100, 1, -100, 2],
                                              [-100, -100, 0, -100, 1, -100, 0]])


if __name__ == "__main__":
    unittest.main()
