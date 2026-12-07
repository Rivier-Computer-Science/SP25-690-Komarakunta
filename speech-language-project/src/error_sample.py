"""Draw wrong and right predictions into a sheet for hand labeling (error analysis).

Usage (from the project folder):
    python src/error_sample.py val  --n 150 --errors 5  --successes 2   # practice, validation
    python src/error_sample.py test --n 400 --errors 10 --successes 3   # final, after the test run

For each of the formal and casual sets it samples, with a fixed seed:
  * `errors` positions where the BIGRAM baseline missed (top-3 does not contain the word),
  * `errors` more where DISTILGPT2 missed,
  * `successes` positions where distilgpt2 was right.
The sheet shows all three models on every sampled position. Fill in the `cause` column
by hand with ONE label per row (if several apply, take the earliest in this list):

  unseen-word            the true word is not in the n-gram vocabulary (in_vocab = False)
  name                   a person, place, organization, or brand name
  slang-informal         slang, abbreviation, misspelling, or tweet-style wording
  rare-word              in the vocabulary but infrequent (target_train_count under about 100)
  unknown-context        (n-gram errors only) a word just before the target is out of vocabulary
  needs-longer-context   (n-gram errors only) the deciding word is outside the 1- or 2-word window
  context-mismatch       the suggestions fit Wikipedia-style text, not this sentence's style
  plausible-alternative  the suggestions would also fit; the true word is one valid choice
  other                  none of the above (explain in notes)

Leave `cause` empty for the success rows; use `notes` to say why it worked.
The script refuses to overwrite an existing sheet, so your labels are never lost.
"""
import argparse
import csv
import random
import sys

import yaml

from ngram import NGramCounts, ROOT, read_sentences

COLUMNS = ["sampled_for", "split", "pos_id", "context", "target", "target_train_count",
           "in_vocab", "bigram_top3", "trigram_top3", "gpt2_top3",
           "bigram_hit", "trigram_hit", "gpt2_hit", "cause", "notes"]


def hit(row, model):
    return row["target"] in row[f"{model}_top3"].split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["val", "test"])
    ap.add_argument("--n", type=int, required=True, help="sentences per split in the run")
    ap.add_argument("--errors", type=int, default=10)
    ap.add_argument("--successes", type=int, default=3)
    args = ap.parse_args()

    out_dir = ROOT / "results" / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.kind}_sheet.csv"
    if out_path.exists():
        sys.exit(f"{out_path.name} already exists. Rename or delete it to make a new sheet.")

    cfg = yaml.safe_load(open(ROOT / "configs" / "config.yaml", encoding="utf-8"))
    counts = NGramCounts(read_sentences(ROOT / "data" / "processed" / "train_formal.jsonl"),
                         cfg["protocol"]["min_word_count"])
    rng = random.Random(cfg["seed"])

    sheet = []
    for split in ("formal", "casual"):
        path = ROOT / "results" / "predictions" / f"{split}_{args.kind}_n{args.n}.csv"
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        chosen = {}

        def take(pool, label, k):
            pool = [r for r in pool if r["pos_id"] not in chosen]
            for r in rng.sample(pool, min(k, len(pool))):
                chosen[r["pos_id"]] = (label, r)

        take([r for r in rows if not hit(r, "bigram")], "bigram_error", args.errors)
        take([r for r in rows if not hit(r, "gpt2")], "gpt2_error", args.errors)
        take([r for r in rows if hit(r, "gpt2")], "success_gpt2", args.successes)

        for label, r in chosen.values():
            t = r["target"]
            ctx = r["context"].split()
            sheet.append({
                "sampled_for": label, "split": split, "pos_id": r["pos_id"],
                "context": ("... " if len(ctx) > 12 else "") + " ".join(ctx[-12:]),
                "target": t,
                "target_train_count": int(counts.uni[counts.stoi[t]]) if t in counts.stoi else "<3",
                "in_vocab": r["in_vocab"],
                "bigram_top3": r["bigram_top3"], "trigram_top3": r["trigram_top3"],
                "gpt2_top3": r["gpt2_top3"],
                "bigram_hit": hit(r, "bigram"), "trigram_hit": hit(r, "trigram"),
                "gpt2_hit": hit(r, "gpt2"), "cause": "", "notes": ""})

    order = {"bigram_error": 0, "gpt2_error": 1, "success_gpt2": 2}
    sheet.sort(key=lambda r: (r["split"], order[r["sampled_for"]]))
    with open(out_path, "w", newline="", encoding="utf-8-sig") as fh:   # BOM: Excel shows emoji
        wr = csv.DictWriter(fh, COLUMNS)
        wr.writeheader()
        wr.writerows(sheet)
    n_err = sum(r["sampled_for"].endswith("error") for r in sheet)
    print(f"Wrote {out_path.name}: {len(sheet)} rows ({n_err} errors to label).")
    print("Open it in Excel, fill in the `cause` column, and save it as CSV.")


if __name__ == "__main__":
    main()