# Error analysis summary (test, 40 labeled errors)

Each column counts why the named model missed (top-3 did not contain the word).

| cause | casual bigram | casual gpt2 | formal bigram | formal gpt2 | total |
|---|---|---|---|---|---|
| unseen-word | 1 | 0 | 2 | 1 | 4 |
| name | 2 | 0 | 1 | 0 | 3 |
| slang-informal | 2 | 0 | 0 | 0 | 2 |
| rare-word | 1 | 2 | 1 | 1 | 5 |
| unknown-context | 1 | 0 | 0 | 0 | 1 |
| needs-longer-context | 2 | 0 | 3 | 0 | 5 |
| plausible-alternative | 1 | 5 | 3 | 7 | 16 |
| other | 0 | 3 | 0 | 1 | 4 |
| **errors** | 10 | 10 | 10 | 10 | 40 |

Tweet-specific causes (name, slang-informal, unknown-context, unseen-word):
- casual bigram: 6 of 10
- casual gpt2: 0 of 10
- formal bigram: 3 of 10
- formal gpt2: 1 of 10

Small samples (about 10 per column): read these as illustrations of mechanisms, not as measured rates.
