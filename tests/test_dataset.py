import json
import tempfile
import unittest
from pathlib import Path

from micro_asr.dataset import read_manifest


class ManifestTest(unittest.TestCase):
    def test_comments_and_relative_audio_are_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.jsonl"
            path.write_text(
                "# generated manifest\n" + json.dumps({"audio": "a.wav", "text": "你 好"}) + "\n",
                encoding="utf-8",
            )
            rows = read_manifest(path)
            self.assertEqual(rows[0]["text"], "你好")
            self.assertEqual(rows[0]["audio"], str(Path(directory) / "a.wav"))


if __name__ == "__main__":
    unittest.main()
