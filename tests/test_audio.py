import struct
import tempfile
import unittest
import wave
from pathlib import Path

from micro_asr.audio import read_wav


class AudioTest(unittest.TestCase):
    def test_read_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tone.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16_000)
                wav.writeframes(struct.pack("<hh", 0, 16_384))
            samples = read_wav(str(path))
            self.assertEqual(len(samples), 2)
            self.assertAlmostEqual(samples[0], 0.0)
            self.assertAlmostEqual(samples[1], 0.5, places=3)


if __name__ == "__main__":
    unittest.main()
