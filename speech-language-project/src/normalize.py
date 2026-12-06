"""Shared text normalization and tokenization for all three models.

Every model (bigram, trigram, distilgpt2) must see text processed by
exactly this code, so the comparison is fair.
"""
import html
import re

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")

# A word = unicode letters, optionally with inner apostrophes (don't, it's)
WORD = r"[^\W\d_]+(?:'[^\W\d_]+)*"
TOKEN_RE = re.compile(rf"<url>|<user>|{WORD}|\d+(?:[.,]\d+)*[^\W\d_]*|\S")
WORD_RE = re.compile(WORD)

# WikiText writes contractions and possessives split off with a space: "don 't",
# "germany 's", "i 'm". Tweets write them whole ("don't"). Rejoin the split form so
# both sources give the same word. Only these endings are rejoined, and only when a
# letter comes right before the space, so quotes like 'hello' are left alone.
CONTRACTION_RE = re.compile(r"(?<=[^\W\d_]) '(s|t|re|ve|ll|d|m)(?![^\W\d_])")
NT_RE = re.compile(r"(?<=[^\W\d_]) (n't)(?![^\W\d_])")     # Penn Treebank style "do n't"


def normalize(text):
    """Lowercase, unify quotes, rejoin split contractions, mask URLs and @mentions,
    strip '#' from hashtags."""
    if not text:
        return ""
    text = html.unescape(text).lower()
    text = text.replace("’", "'").replace("‘", "'")
    # WikiText raw marks hyphens/commas/periods inside words as ' @-@ ' etc.
    text = text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    text = CONTRACTION_RE.sub(r"'\1", text)
    text = NT_RE.sub(r"\1", text)
    text = URL_RE.sub(" <url> ", text)
    text = MENTION_RE.sub(" <user> ", text)
    text = HASHTAG_RE.sub(r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    """Normalize, then split into words, numbers, placeholders, and single symbols."""
    return TOKEN_RE.findall(normalize(text))


def is_word(token):
    """True only for alphabetic words. Only these are scored as targets or suggested."""
    return WORD_RE.fullmatch(token) is not None


if __name__ == "__main__":
    tests = [
        "QT @user In the original draft of the 7th book, Remus Lupin survived the Battle of Hogwarts. #HappyBirthdayRemusLupin",
        "",
        "\U0001F602\U0001F602\U0001F602",
        "Check this out https://t.co/abc123 lol",
        "He said it's well @-@ known .",
        "Don’t worry!!!",
        # contraction rejoining: WikiText style (split) and tweet style (whole)
        "Germany 's actions , I don 't know , they 're here , we 've seen , I 'm sure",
        "He 'd say it 'll work and she did n't",
        "the players ' union sang ' hello ' and rock 'n' roll",
    ]
    for t in tests:
        toks = tokenize(t)
        print(repr(t))
        print("  tokens  :", toks)
        print("  scorable:", [w for w in toks if is_word(w)])