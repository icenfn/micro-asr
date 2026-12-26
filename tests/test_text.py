import unittest

from micro_asr.text import greedy_ctc_decode, normalize_text, restore_punctuation


class TextTest(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_text("  你好，世界！\n"), "你好世界")
        self.assertEqual(normalize_text("你好，世界！", keep_punctuation=True), "你好，世界！")

    def test_punctuation_keeps_content(self):
        source = "你好世界但是今天很好"
        output = restore_punctuation(source, max_clause_chars=20)
        self.assertEqual("".join(char for char in output if char not in "，。！？；：、"), source)
        self.assertTrue(output.endswith("。"))

    def test_ctc_collapse(self):
        self.assertEqual(greedy_ctc_decode([0, 1, 1, 0, 2, 2, 0], ["<blank>", "你", "好"]), "你好")


if __name__ == "__main__":
    unittest.main()
