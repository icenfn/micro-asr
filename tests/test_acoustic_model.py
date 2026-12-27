import importlib.util
import unittest

from micro_asr.dataset import ctc_collate
from micro_asr.frontend import build_frontend_class
from micro_asr.model import build_model_class


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the train extra")
class AcousticModelTest(unittest.TestCase):
    def test_window_and_hop_match_sdk(self):
        import torch

        frontend = build_frontend_class()()
        # The first frame ends at sample 399, independently of the FFT size.
        audio = torch.zeros(560)
        audio[450] = 1
        features = frontend(audio)
        self.assertEqual(features.shape, (1, 2, 40))
        torch.testing.assert_close(features[:, :1], frontend(audio[:400]))
        torch.testing.assert_close(features[:, 1:], frontend(audio[160:]))
        self.assertEqual(frontend(audio[:559]).size(1), 1)

    def test_padded_batch_agrees_with_individual_inference(self):
        import torch

        torch.manual_seed(7)
        model = build_model_class()(vocab_size=3, conv_channels=4, rnn_hidden=8).eval()
        batch = [(torch.randn(n, 40), torch.tensor([1])) for n in (6, 7, 12)]
        padded, _, lengths, _ = ctc_collate(batch)
        with torch.inference_mode():
            logits, valid = model(padded, lengths)
            self.assertEqual(valid.tolist(), [3, 4, 6])
            for i, (features, _) in enumerate(batch):
                single = model(features.unsqueeze(0))
                torch.testing.assert_close(logits[i, :valid[i]], single[0])
