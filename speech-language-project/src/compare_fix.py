"""Before/after comparison for the contraction fix (validation only).

Reads the frozen copies in results/before_contraction_fix/ and the current results,
then writes results/contraction_fix_comparison.md (a table ready for the report).

Usage (from the project folder):  python src/compare_fix.py

The casual validation sample is the same 150 tweets before and after the fix, so it
is compared word by word (paired). The formal sample is a different draw, because
formal_val lost 2 sentences, so formal differences mix the fix with sampling noise.
"""
import csv
import json
from collections import Counter

from ngram import ROOT

RES = ROOT / "results"
BEFORE = RES / "before_contraction_fix"
MODELS = ("bigram", "trigram", "gpt2")


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_preds(path):
    with open(path, encoding="utf-8") as fh:
        return {r["pos_id"]: r for r in csv.DictReader(fh)}


def hit(row, model):
    return row["target"] in row[f"{model}_top3"].split()


def ci(v, digits=3):
    return f"{v[0]:.{digits}f} [{v[1]:.{digits}f}, {v[2]:.{digits}f}]"


def main():
    lines = ["# Contraction fix: before vs after (validation)", ""]

    # 1. Data sizes
    db, da = load_json(BEFORE / "data_stats.json"), load_json(RES / "data_stats.json")
    lines += ["## Data splits", "", "| split | sentences before | after | words before | after |",
              "|---|---|---|---|---|"]
    for s in da:
        lines.append(f"| {s} | {db[s]['sentences']:,} | {da[s]['sentences']:,} | "
                     f"{db[s]['words']:,} | {da[s]['words']:,} |")

    # 2. Tuning (full formal validation set, not a sample)
    tb, ta = load_json(BEFORE / "tuned_params.json"), load_json(RES / "tuned_params.json")
    lines += ["", "## Tuning on the full formal validation set", "",
              "| | before | after |", "|---|---|---|",
              f"| OOV rate | {tb['val_oov_rate']:.1%} | {ta['val_oov_rate']:.1%} |",
              f"| bigram k | {tb['bigram']['k']} | {ta['bigram']['k']} |",
              f"| bigram perplexity | {tb['bigram']['val_perplexity']:.1f} | {ta['bigram']['val_perplexity']:.1f} |",
              f"| trigram weights | {tuple(tb['trigram']['lambdas'])} | {tuple(ta['trigram']['lambdas'])} |",
              f"| trigram perplexity | {tb['trigram']['val_perplexity']:.1f} | {ta['trigram']['val_perplexity']:.1f} |"]

    # 3. Metrics with 95% CIs
    mb, ma = load_json(BEFORE / "metrics_val_n150.json"), load_json(RES / "metrics_val_n150.json")
    rows = [("top-3 formal", "acc_formal", 3), ("top-3 casual", "acc_casual", 3),
            ("drop (formal - casual)", "drop", 3), ("perplexity ratio casual/formal", "ppl_ratio", 2)]
    lines += ["", "## Validation metrics (95% bootstrap CI)", "",
              "| model | metric | before | after |", "|---|---|---|---|"]
    for m in MODELS:
        for label, key, d in rows:
            lines.append(f"| {m} | {label} | {ci(mb['models'][m][key], d)} | {ci(ma['models'][m][key], d)} |")
    lines += ["", "## Survival test (drop minus the bigram's drop)", "",
              "| model | before | after |", "|---|---|---|"]
    for m in ("trigram", "gpt2"):
        b, a = mb["vs_bigram"][m], ma["vs_bigram"][m]
        lines.append(f"| {m} | {ci(b['drop_difference'])}: {b['verdict']} | "
                     f"{ci(a['drop_difference'])}: {a['verdict']} |")

    # 4. Paired word-by-word comparison on the casual sample
    pb = load_preds(BEFORE / "casual_val_n150.csv")
    pa = load_preds(RES / "predictions" / "casual_val_n150.csv")
    common = sorted(set(pb) & set(pa))
    newly_known = [p for p in common if pb[p]["in_vocab"] == "False" and pa[p]["in_vocab"] == "True"]
    lines += ["", "## Casual sample, word by word (paired)", "",
              f"Positions in both runs: {len(common)} of {len(pb)} before / {len(pa)} after.",
              f"Targets that were unknown before and are known now: {len(newly_known)}.",
              "Most common: " + ", ".join(f"{w} ({c})" for w, c in
                                          Counter(pa[p]["target"] for p in newly_known).most_common(10)),
              "", "| model | hits gained | hits lost | net |", "|---|---|---|---|"]
    for m in MODELS:
        gained = sum(1 for p in common if hit(pa[p], m) and not hit(pb[p], m))
        lost = sum(1 for p in common if hit(pb[p], m) and not hit(pa[p], m))
        lines.append(f"| {m} | {gained} | {lost} | {gained - lost:+d} |")

    lines += ["", "Note: the formal sample differs before and after (formal_val lost 2 sentences, "
              "so the seeded draw of 150 changed); formal differences include sampling noise."]

    text = "\n".join(lines) + "\n"
    with open(RES / "contraction_fix_comparison.md", "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print("Saved results/contraction_fix_comparison.md")


if __name__ == "__main__":
    main()