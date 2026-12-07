"""Count the hand labels in an error-analysis sheet into a summary table.

Usage (from the project folder):
    python src/error_summary.py test      # reads results/error_analysis/test_sheet.csv
    python src/error_summary.py val       # the practice sheet

Writes results/error_analysis/<kind>_summary.md and prints it. Stops if an error row
has no label or a label that is not in the list, so typos cannot slip into the counts.
"""
import argparse
import csv
import sys
from collections import Counter

from ngram import ROOT

LABELS = ["unseen-word", "name", "slang-informal", "rare-word", "unknown-context",
          "needs-longer-context", "context-mismatch", "plausible-alternative", "other"]
GROUPS = [("casual", "bigram_error"), ("casual", "gpt2_error"),
          ("formal", "bigram_error"), ("formal", "gpt2_error")]
TWEET_SPECIFIC = {"unseen-word", "name", "slang-informal", "unknown-context"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["val", "test"])
    args = ap.parse_args()
    folder = ROOT / "results" / "error_analysis"
    with open(folder / f"{args.kind}_sheet.csv", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))

    errors = [r for r in rows if r["sampled_for"].endswith("_error")]
    bad = [(i + 2, r["target"], r["cause"]) for i, r in enumerate(rows)
           if r["sampled_for"].endswith("_error") and r["cause"].strip() not in LABELS]
    if bad:
        sys.exit("Fix these rows first (Excel row, target, label): " + str(bad))

    counts = {g: Counter(r["cause"].strip() for r in errors
                         if (r["split"], r["sampled_for"]) == g) for g in GROUPS}
    n = {g: sum(c.values()) for g, c in counts.items()}
    head = [f"{s} {m.replace('_error', '')}" for s, m in GROUPS]
    lines = [f"# Error analysis summary ({args.kind}, {len(errors)} labeled errors)", "",
             "Each column counts why the named model missed (top-3 did not contain the word).", "",
             "| cause | " + " | ".join(head) + " | total |",
             "|---|" + "---|" * (len(GROUPS) + 1)]
    for lab in LABELS:
        vals = [counts[g][lab] for g in GROUPS]
        if sum(vals):
            lines.append(f"| {lab} | " + " | ".join(map(str, vals)) + f" | {sum(vals)} |")
    lines.append("| **errors** | " + " | ".join(str(n[g]) for g in GROUPS) + f" | {len(errors)} |")
    lines += ["", "Tweet-specific causes (" + ", ".join(sorted(TWEET_SPECIFIC)) + "):"]
    for g, h in zip(GROUPS, head):
        k = sum(counts[g][lab] for lab in TWEET_SPECIFIC)
        lines.append(f"- {h}: {k} of {n[g]}")
    lines += ["", "Small samples (about 10 per column): read these as illustrations of "
              "mechanisms, not as measured rates."]

    text = "\n".join(lines) + "\n"
    out = folder / f"{args.kind}_summary.md"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()