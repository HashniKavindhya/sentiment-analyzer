"""Score short English text with the offline VADER lexicon and rules."""

import argparse
from dataclasses import asdict, dataclass
import json
import sys

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05


@dataclass(frozen=True)
class Sentiment:
    label: str
    compound: float
    positive: float
    neutral: float
    negative: float


def classify(compound: float) -> str:
    if compound >= POSITIVE_THRESHOLD:
        return "positive"
    if compound <= NEGATIVE_THRESHOLD:
        return "negative"
    return "neutral"


def analyze(text: str) -> Sentiment:
    if not text.strip():
        raise ValueError("Enter text containing at least one non-whitespace character.")
    scores = SentimentIntensityAnalyzer().polarity_scores(text)
    return Sentiment(
        label=classify(scores["compound"]),
        compound=scores["compound"],
        positive=scores["pos"],
        neutral=scores["neu"],
        negative=scores["neg"],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("text", nargs="?", help="Text to score. Quote multi-word input.")
    source.add_argument("--stdin", action="store_true", help="Read the text from standard input.")
    parser.add_argument("--json", action="store_true", help="Print a JSON object for scripts.")
    args = parser.parse_args(argv)

    try:
        result = analyze(sys.stdin.read() if args.stdin else args.text)
    except ValueError as error:
        parser.error(str(error))

    if args.json:
        print(json.dumps(asdict(result)))
    else:
        print(f"Sentiment: {result.label.title()}")
        print(f"Compound:  {result.compound:+.4f}")
        print(f"Breakdown: positive {result.positive:.3f} | "
              f"neutral {result.neutral:.3f} | negative {result.negative:.3f}")


if __name__ == "__main__":
    main()
