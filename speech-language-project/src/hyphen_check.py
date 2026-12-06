"""How often do hyphens split a word, and does distilgpt2 do worse right after one?

The shared tokenizer splits hyphenated words ("well-known" -> well - known) for BOTH
sources, and distilgpt2 then reads them with spaces ("well - known"), which is not
how it saw such words in training. This reads the saved validation predictions
(no model is run) and reports, for formal and casual separately:
  * how many scored words come right after a "-" token (the second half of a
    hyphenated word, e.g. "known"),
  * each model's top-3 accuracy on those words and on all other words.

Usage (from the project folder):  python src/hyphen_check.py
"""
import csv

from ngram import ROOT

MODELS = ("bigram", "trigram", "gpt2")


def main():
    for split in ("formal", "casual"):
        path = ROOT / "results" / "predictions" / f"{split}_val_n150.csv"
        with open(path, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        after = [r for r in rows if r["context"].split()[-1:] == ["-"]]
        other = [r for r in rows if r["context"].split()[-1:] != ["-"]]
        print(f"\n{split}: {len(after)} of {len(rows)} scored words come right after '-' "
              f"({len(after) / len(rows):.1%})")
        print(f"  {'model':<9}{'after -':>10}{'all others':>12}")
        for m in MODELS:
            acc = [sum(r["target"] in r[f"{m}_top3"].split() for r in g) / len(g) if g else float("nan")
                   for g in (after, other)]
            print(f"  {m:<9}{acc[0]:>10.3f}{acc[1]:>12.3f}")
        for r in after[:5]:
            ctx = r["context"].split()
            print(f"    e.g. ... {' '.join(ctx[-4:])} [{r['target']}]  gpt2: {r['gpt2_top3']}")


if __name__ == "__main__":
    main()