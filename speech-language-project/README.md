# From News to Chat: Does Predictive Text Survive a Change of Style?
A Comparative Study of Bigram, Trigram, and Neural (distilgpt2) Next-Word Prediction

## Problem and Motivation
Phone keyboards suggest the next word as you type. Their models are usually built and measured on
clean, edited text such as news and encyclopedia articles, but people use them for casual messages
full of slang, abbreviations, names, hashtags and emoji. How well a predictor transfers from formal
to casual writing is rarely checked. This project measures that gap: three predictors are built or
used on formal text (Wikipedia) and evaluated on both formal text and casual text (tweets). Comparing
a bigram and a trigram isolates the effect of context length (one vs two previous words), and the
pretrained neural model shows whether large-scale pretraining helps a predictor survive the change
of style.

## Models
1. **Bigram**: add-k smoothing, written from scratch (numpy), trained on 5M words of WikiText-103
2. **Trigram**: linear interpolation of unigram, bigram and trigram estimates, written from scratch
3. **distilgpt2**: pretrained neural language model, used as-is (no training), turned into a whole-word predictor

## Experiments
1. Top-3 next-word accuracy and per-word perplexity on formal (WikiText) and casual (tweets) text
2. Formal-to-casual drop per model, with a pre-registered "survival" test against the bigram
3. Diagnostics: in-vocabulary-only accuracy, a contraction-fix before/after comparison, hyphen-spacing check
4. Error analysis: 40 hand-labeled errors with a fixed label scheme
5. Responsible-use probe: occupation prompts and he/she pronoun suggestions
6. Inference demo with edge cases (empty input, emoji, URLs, unknown words, very long input)

## Evaluation Metrics
* Top-3 accuracy over all scored words (primary)
* Top-3 accuracy on in-vocabulary targets only
* Per-word perplexity (in-vocabulary targets) and the casual/formal perplexity ratio
* 95% sentence-level bootstrap confidence intervals, paired across models

**Question.** Does the drop in top-3 next-word accuracy from formal to casual text differ between the models?

**Pre-registered success criterion** (`configs/config.yaml`, committed before any test data was used):
a model "survives" the change of style if its formal-to-casual drop is smaller than the bigram's,
and the 95% paired-bootstrap interval of the difference excludes 0.

## Main result (test sets, 800 sentences each, run once)

| model | top-3 formal | top-3 casual | drop | drop minus bigram's drop |
|---|---|---|---|---|
| bigram | 0.261 | 0.136 | 0.126 [0.115, 0.135] | (baseline) |
| trigram | 0.290 | 0.150 | 0.140 [0.128, 0.151] | +0.014 [0.008, 0.020], larger |
| distilgpt2 | 0.358 | 0.251 | 0.107 [0.094, 0.121] | −0.019 [−0.030, −0.007], smaller |

distilgpt2 meets the criterion; the trigram's drop is significantly larger than the bigram's.
Per-word perplexity rises 5.8× (bigram), 4.8× (trigram) and 2.7× (distilgpt2) from formal to casual.
Full numbers: `results/metrics_test_n800.json`. Error analysis: `results/error_analysis/test_summary.md`.

## Setup

Run on Windows with Anaconda, CPU only (exact platform and versions are in `results/predictions/*.info.json`).

```
conda create -n newschat python=3.11 -y
conda activate newschat
pip install -r requirements.txt
```

All commands below are run from this folder (`speech-language-project`).

## Data

| role | dataset | source |
|---|---|---|
| formal (train, validation, test) | WikiText-103, raw (`wikitext-103-raw-v1`) | Hugging Face `Salesforce/wikitext` |
| casual (validation, test) | TweetEval, `sentiment` config (text only; labels ignored) | Hugging Face `cardiffnlp/tweet_eval` |

Both are downloaded automatically by `src/data.py` on first run (a few hundred MB, cached by Hugging Face).
Generated data goes to `data/processed/`, which is not committed (see `.gitignore`).

**Licenses** (from the Hugging Face dataset cards):
- WikiText-103: Creative Commons Attribution-ShareAlike (CC BY-SA 4.0).
- TweetEval `sentiment` subset: Creative Commons Attribution 3.0 Unported. All TweetEval data also
  requires complying with the Twitter (X) Terms of Service and API Terms of Service. Only tweet text is
  used, already anonymized by the dataset (@mentions appear as `@user`). The prediction files in
  `results/predictions/` contain the normalized text of the sampled tweets as context; the raw
  datasets themselves are not stored in this repository.

**Citations**
- Merity, S., Xiong, C., Bradbury, J., and Socher, R. (2016). Pointer Sentinel Mixture Models. arXiv:1609.07843. (WikiText)
- Barbieri, F., Camacho-Collados, J., Espinosa-Anke, L., and Neves, L. (2020). TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification. Findings of EMNLP.
- Rosenthal, S., Farra, N., and Nakov, P. (2017). SemEval-2017 Task 4: Sentiment Analysis in Twitter. Proceedings of SemEval-2017. (original source of the `sentiment` subset)

**Split rules** (`src/data.py`):
- training text = the first 5,000,000 words of WikiText-103 train, in dataset order;
- text is normalized and tokenized by one shared function (`src/normalize.py`) for every model;
- one row per sentence (split at `.` `!` `?`), sentences with fewer than 3 words dropped;
- validation and test sentences that also appear in training are removed, and each test split is also
  checked against its validation split; repeated sentences within a split are removed;
- example IDs (`<prefix>_<source row>_<sentence>`) of every split are saved in `results/split_ids/`;
  counts are in `results/data_stats.json`.

## Evaluation protocol (word level, the same for every model)

- **Word boundaries:** a word is a lowercase alphabetic string, apostrophes allowed inside (`don't`).
  Punctuation, numbers, emoji and the `<url>` / `<user>` placeholders stay in the context but are never scored.
- **Context normalization:** lowercase; URLs → `<url>`; @mentions → `<user>`; `#` removed from hashtags;
  WikiText's split contractions rejoined (`don 't` → `don't`).
- **Scored positions:** every alphabetic word with at least one token before it in its sentence.
  All models score exactly the same positions.
- **Unknown words:** the n-gram vocabulary is training words seen at least 3 times; the rest are `<unk>`.
  `<unk>` is never suggested, and an unknown true word counts as a miss. Accuracy is also reported
  on in-vocabulary targets only.
- **distilgpt2 as a word predictor:** a word's probability is the product of its subword probabilities
  times the probability that the word ends there; the top-3 search expands the 10 best word starts
  (3 continuations per step, at most 4 subwords). Settings are in `configs/config.yaml`.
- **Perplexity** is per word for all models (not per subword token).
- **Uncertainty:** 1,000 bootstrap resamples of sentences (formal and casual resampled separately,
  the same resample for every model), 95% percentile intervals.

## How to reproduce (run order)

| # | command | what it does | time (CPU) |
|---|---|---|---|
| 1 | `python src/data.py` | download, normalize, split, remove leakage | a few min |
| 2 | `python src/tune.py` | tune bigram k and trigram weights on formal validation only | 1–2 min |
| 3 | `python src/gpt2_words.py` | self-checks of the distilgpt2 word predictor (optional) | 1 min |
| 4 | `python src/run_eval.py formal_val --n 150` and `... casual_val --n 150` | development predictions | about 15 + 5 min |
| 5 | `python src/metrics.py val --n 150` | development metrics with intervals | seconds |
| 6 | `python src/hyphen_check.py` | size of the hyphen-spacing issue | seconds |
| 7 | `python src/run_eval.py formal_test --n 800 --final` | final formal predictions (allowed once) | about 60 min |
| 8 | `python src/run_eval.py casual_test --n 800 --final` | final casual predictions (allowed once) | about 30 min |
| 9 | `python src/metrics.py test --n 800` | final metrics and survival test | seconds |
| 10 | `python src/error_sample.py test --n 800 --errors 10 --successes 3` | sheet for hand labeling (refuses to overwrite) | seconds |
| 11 | `python src/error_summary.py test` | counts the hand labels | seconds |
| 12 | `python src/bias_check.py` | occupation and pronoun probe | 1 min |
| 13 | `python src/infer.py --demo` | inference demo with edge cases | 1 min |

Interactive use: `python src/infer.py` (type text, `q` to quit) or `python src/infer.py "thanks for the"`.

Test splits refuse to run without `--final` and refuse a second run. Seed 42 is used everywhere.
Every prediction is saved with its ID in `results/predictions/`, so every metric can be recomputed
without running a model. Model revision, library versions, hardware and runtime of each run are in
the matching `*.info.json` file.

## Protocol revision made during development

Validation error analysis (`results/error_analysis/val_sheet.csv`) showed that WikiText splits
contractions (`don 't`) while tweets keep them whole (`don't`). The shared normalizer was changed to
rejoin them, the data rebuilt, the n-grams retuned (settings unchanged) and validation rerun, all
before any test data was used. Before/after numbers: `results/contraction_fix_comparison.md`;
frozen "before" files: `results/before_contraction_fix/`. A hyphen-spacing issue was measured and
left unchanged (`results/hyphen_check.txt`). Both are recorded in `configs/config.yaml`.

## Repository layout

```
configs/config.yaml        settings, seed, protocol, success criterion, final-run plan
src/normalize.py           shared normalization and tokenizer
src/data.py                download, split, leakage removal
src/ngram.py               bigram and trigram models
src/evaluate.py, tune.py   shared scoring rules; tuning on validation
src/gpt2_words.py          whole-word top-3 and probabilities for distilgpt2
src/run_eval.py            predictions for one split (test splits once only)
src/metrics.py             accuracy, perplexity, bootstrap intervals, survival test
src/error_sample.py, error_summary.py   error-analysis sheet and label counts
src/bias_check.py          responsible-use probe (occupations and pronouns)
src/infer.py               inference tool and demo
src/compare_fix.py, hyphen_check.py     diagnostics for the protocol revision
results/                   all saved outputs (predictions, metrics, tables, analysis)
```

## Limitations (short)

Lowercase only (capitalized forms are not counted for distilgpt2); a seeded sample of 800 sentences
per test set rather than the full sets (compute limit); top-3 exact match counts reasonable
alternatives as misses; small hand-labeled error sample (40 errors); binary pronouns only in the bias probe.

## Acknowledgements
Code assistance provided by Claude (Anthropic), which also explained methods and suggested
error-analysis labels. All code was reviewed, run, and checked by the author; the author ran every
experiment, made the design decisions (including adopting the contraction fix after validation error
analysis and fixing the test size before the test run), confirmed the hand labels, and wrote the report.
Pretrained model (distilgpt2) and datasets sourced from Hugging Face.
