"""Testes das métricas de texto (ROUGE, Token-F1, Exact Match)."""
import unittest

import ada_llm.evaluation.metricas_texto as m


class MetricTests(unittest.TestCase):
    def test_tokenize_keeps_accents(self):
        self.assertEqual(m.tokenize("Ação, CORAÇÃO e pé!"), ["ação", "coração", "e", "pé"])

    def test_identical_texts_score_one(self):
        scores = m.score_pairs(["o paciente tem febre"], ["O paciente tem febre."])
        self.assertTrue(all(v == 1.0 for v in scores.values()), scores)

    def test_rouge_l_uses_longest_common_subsequence(self):
        # LCS de "a b c d" e "a c d e" = "a c d" (3): P=3/4, R=3/4
        self.assertAlmostEqual(m.rouge_l("a b c d", "a c d e"), 0.75)

    def test_rouge_2_and_token_f1(self):
        self.assertAlmostEqual(m.rouge_n("a b c", "a b d", 2), 0.5)
        self.assertAlmostEqual(m.token_f1("a a b", "a b b"), 2 / 3)

    def test_empty_prediction_scores_zero(self):
        self.assertEqual(m.rouge_l("", "algo"), 0.0)
        self.assertEqual(m.exact_match("", "algo"), 0.0)

    def test_score_pairs_validates_sizes(self):
        with self.assertRaises(ValueError):
            m.score_pairs(["a"], [])


if __name__ == "__main__":
    unittest.main()
