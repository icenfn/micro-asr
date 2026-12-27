import unittest

from tools.evaluate import edit_distance, score
from tools.generate_commands import prompts


class CommandTest(unittest.TestCase):
    def test_held_out_pairs_and_voice(self):
        clips = list(prompts())
        self.assertEqual(len(clips), 192)
        self.assertEqual(len({item[2:] for item in clips}), len(clips))
        pairs = {
            split: {text[2:] for name, text, *_ in clips if name == split}
            for split in ("train", "dev", "test", "test_voice")
        }
        self.assertEqual(pairs["train"], pairs["dev"])
        self.assertEqual(len(pairs["test"]), 4)
        self.assertTrue(pairs["train"].isdisjoint(pairs["test"]))
        self.assertEqual(pairs["test"], pairs["test_voice"])
        variants = {voice for name, _, _, voice, *_ in clips if name == "test_voice"}
        self.assertTrue(variants.isdisjoint(voice for name, _, _, voice, *_ in clips if name != "test_voice"))

    def test_cer_weights_by_reference_length(self):
        self.assertEqual(edit_distance("打开灯", "打开电灯"), 1)
        self.assertEqual(edit_distance("打开灯", "开灯"), 1)
        self.assertEqual(edit_distance("灯", "风"), 1)
        self.assertEqual(edit_distance("打开灯", ""), 3)
        self.assertEqual(score(["打开灯", "灯"], ["打开灯", ""]), {
            "clips": 2, "exact": 1, "characters": 4, "edits": 1, "cer": 0.25,
        })
        with self.assertRaises(ValueError):
            score([], [])
        with self.assertRaises(ValueError):
            score(["灯"], [])
