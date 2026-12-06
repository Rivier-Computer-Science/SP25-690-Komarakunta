# Contraction fix: before vs after (validation)

## Data splits

| split | sentences before | after | words before | after |
|---|---|---|---|---|
| train_formal | 236,263 | 238,428 | 5,000,029 | 5,000,068 |
| formal_val | 8,259 | 8,257 | 173,681 | 172,162 |
| formal_test | 9,425 | 9,424 | 194,994 | 193,487 |
| casual_val | 3,192 | 3,192 | 36,393 | 36,393 |
| casual_test | 16,791 | 16,791 | 166,439 | 166,433 |

## Tuning on the full formal validation set

| | before | after |
|---|---|---|
| OOV rate | 3.0% | 3.2% |
| bigram k | 0.003 | 0.003 |
| bigram perplexity | 793.1 | 853.3 |
| trigram weights | (0.3, 0.4, 0.3) | (0.3, 0.4, 0.3) |
| trigram perplexity | 458.4 | 486.8 |

## Validation metrics (95% bootstrap CI)

| model | metric | before | after |
|---|---|---|---|
| bigram | top-3 formal | 0.277 [0.262, 0.291] | 0.259 [0.245, 0.273] |
| bigram | top-3 casual | 0.164 [0.147, 0.182] | 0.168 [0.152, 0.186] |
| bigram | drop (formal - casual) | 0.113 [0.090, 0.135] | 0.091 [0.067, 0.114] |
| bigram | perplexity ratio casual/formal | 3.64 [2.83, 4.75] | 3.05 [2.35, 4.10] |
| trigram | top-3 formal | 0.299 [0.284, 0.314] | 0.283 [0.268, 0.300] |
| trigram | top-3 casual | 0.167 [0.151, 0.184] | 0.171 [0.155, 0.188] |
| trigram | drop (formal - casual) | 0.132 [0.109, 0.154] | 0.113 [0.090, 0.135] |
| trigram | perplexity ratio casual/formal | 3.04 [2.43, 3.89] | 2.75 [2.16, 3.57] |
| gpt2 | top-3 formal | 0.350 [0.334, 0.367] | 0.340 [0.322, 0.357] |
| gpt2 | top-3 casual | 0.266 [0.245, 0.287] | 0.266 [0.245, 0.287] |
| gpt2 | drop (formal - casual) | 0.085 [0.057, 0.110] | 0.074 [0.046, 0.100] |
| gpt2 | perplexity ratio casual/formal | 1.64 [1.18, 2.23] | 1.54 [1.12, 2.17] |

## Survival test (drop minus the bigram's drop)

| model | before | after |
|---|---|---|
| trigram | 0.019 [0.007, 0.031]: drop significantly LARGER than the bigram's (interval excludes 0) | 0.022 [0.009, 0.035]: drop significantly LARGER than the bigram's (interval excludes 0) |
| gpt2 | -0.029 [-0.057, -0.003]: drop significantly SMALLER than the bigram's (interval excludes 0) | -0.017 [-0.044, 0.011]: no significant difference from the bigram's drop (interval includes 0) |

## Casual sample, word by word (paired)

Positions in both runs: 1644 of 1644 before / 1644 after.
Targets that were unknown before and are known now: 22.
Most common: don't (5), i'm (3), i've (2), i'll (2), doesn't (2), can't (1), haven't (1), couldn't (1), they're (1), group's (1)

| model | hits gained | hits lost | net |
|---|---|---|---|
| bigram | 8 | 1 | +7 |
| trigram | 8 | 1 | +7 |
| gpt2 | 0 | 0 | +0 |

Note: the formal sample differs before and after (formal_val lost 2 sentences, so the seeded draw of 150 changed); formal differences include sampling noise.
