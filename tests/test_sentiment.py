import json
from pathlib import Path
import subprocess
import sys
import unittest

from sentiment import analyze, classify


CLI = Path(__file__).resolve().parents[1] / "sentiment.py"


def run_cli(*args, text=None):
    return subprocess.run(
        [sys.executable, str(CLI), *args], input=text, capture_output=True, text=True,
    )


class SentimentTests(unittest.TestCase):
    def test_compound_thresholds_include_both_boundaries(self):
        cases = [(0.05, "positive"), (0.0499, "neutral"), (0, "neutral"),
                 (-0.0499, "neutral"), (-0.05, "negative")]
        for compound, expected in cases:
            with self.subTest(compound=compound):
                self.assertEqual(classify(compound), expected)

    def test_labels_and_score_ranges_on_known_examples(self):
        cases = [("I love this product!", "positive"), ("This is not good.", "negative"),
                 ("The meeting starts at noon.", "neutral")]
        for text, label in cases:
            with self.subTest(text=text):
                result = analyze(text)
                self.assertEqual(result.label, label)
                self.assertGreaterEqual(result.compound, -1)
                self.assertLessEqual(result.compound, 1)
                breakdown = (result.positive, result.neutral, result.negative)
                self.assertTrue(all(0 <= value <= 1 for value in breakdown))
                self.assertAlmostEqual(sum(breakdown), 1, delta=0.002)

    def test_negation_changes_the_sentiment(self):
        self.assertGreater(analyze("This is good.").compound, 0)
        self.assertLess(analyze("This is not good.").compound, 0)

    def test_blank_text_is_rejected_by_the_api(self):
        with self.assertRaisesRegex(ValueError, "non-whitespace"):
            analyze(" \t\n ")

    def test_cli_prints_a_readable_summary(self):
        result = run_cli("I love this product!")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Sentiment: Positive", result.stdout)
        self.assertIn("Compound:", result.stdout)
        self.assertIn("Breakdown:", result.stdout)
        self.assertEqual(result.stderr, "")

    def test_cli_accepts_stdin_and_emits_a_single_json_object(self):
        result = run_cli("--stdin", "--json", text="This is not good.\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        score = json.loads(result.stdout)
        self.assertEqual(set(score), {"label", "compound", "positive", "neutral", "negative"})
        self.assertEqual(score["label"], "negative")
        self.assertLessEqual(score["compound"], -0.05)

    def test_cli_rejects_missing_conflicting_and_blank_inputs(self):
        for flags in [(), ("--stdin", "Both sources"), ("   ",)]:
            with self.subTest(flags=flags):
                result = run_cli(*flags)
                self.assertEqual(result.returncode, 2)
                self.assertIn("error:", result.stderr)
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
