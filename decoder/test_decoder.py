import unittest

import torch

from decoder.evaluate import Reader, outcome_logits, worlds
from decoder.model import VOCABS, YES, Decoder, K, encode
from lexicon.models import logs


class TransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4812)
        self.events = logs(torch.Generator().manual_seed(134), 12, 9)

    @torch.inference_mode()
    def test_incremental_forecast(self):
        n, t, _ = self.events.shape
        for mode in VOCABS:
            net = Decoder(mode, 8)
            reader = Reader(net, n)
            margins = outcome_logits(net, self.events)
            for j in range(t):
                w, a, y = self.events[:, j].T
                predicted = reader.scores(w[:, None])[:, 0]
                torch.testing.assert_close(
                    predicted[torch.arange(n), a - K], margins[:, j], atol=1e-5, rtol=1e-5
                )
                reader.update(w, a - K, y == YES)
            full = Reader(net, n, self.events)
            words = torch.arange(K).expand(n, K)
            torch.testing.assert_close(
                reader.scores(words), full.scores(words), atol=1e-5, rtol=1e-5
            )

    def test_encode_and_labels(self):
        w, a, y = torch.cartesian_prod(
            torch.arange(K), K + torch.arange(K), YES + torch.arange(2)
        ).T
        events = torch.stack([w, a, y], 1)[:, None]
        for mode, vocab in VOCABS.items():
            symbols = encode(events, mode)
            self.assertEqual(len(symbols.unique(dim=0)), 32)
            self.assertEqual(symbols.max().item(), vocab - 1)
            self.assertEqual(symbols.min().item(), 0)

    def test_change(self):
        _, truth = worlds("swap", 80)
        self.assertTrue((truth[:, 11] != truth[:, 12]).all())

    @torch.inference_mode()
    def test_mask(self):
        for mode in VOCABS:
            net = Decoder(mode, 4)
            seq = self.events.clone()
            original = outcome_logits(net, seq)
            seq[:, 3:, 2] = 2 * YES + 1 - seq[:, 3:, 2]
            seq[:, 4:, 0] = (seq[:, 4:, 0] + 1) % K
            new = outcome_logits(net, seq)
            torch.testing.assert_close(original[:, :4], new[:, :4])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
