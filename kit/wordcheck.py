"""Did the recording say the script? Compares the text with what a speech recogniser heard.

Forgiving about how the same sound gets written down: case, punctuation, hyphens and joined words,
digits, British or American spelling, and names (a recogniser spells an unusual name by sound).
Strict about everything else: a missing, extra, repeated or different word fails.
"""
import re
from difflib import SequenceMatcher
from functools import lru_cache

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen").split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()
ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
           "twelve": "twelfth"}
TITLES = {"mr": "mister", "mrs": "missis", "dr": "doctor"}
# words that sound the same, so a correct recording can be written down either way
SAME_SOUND = [{"to", "too", "two"}, {"for", "four"}, {"one", "won"}, {"son", "sun"}, {"there", "their"},
              {"no", "know"}, {"new", "knew"}, {"right", "write"}, {"by", "buy"}, {"whole", "hole"},
              {"see", "sea"}, {"wait", "weight"}]


def number(n):
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (f" {ONES[n % 10]}" if n % 10 else "")
    for size, name in ((1_000_000, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            return f"{number(n // size)} {name}" + (f" {number(n % size)}" if n % size else "")


def _digits(m, years):
    n, suffix = int(m[1]), m[2]
    if years and 1100 <= n <= 2099 and n % 100 >= 10 and not suffix:
        return f"{number(n // 100)} {number(n % 100)}"
    words = number(n).split() if n < 1_000_000_000 else [m[1]]
    if suffix in ("st", "nd", "rd", "th"):
        last = words[-1]
        words[-1] = ORDINAL.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    elif suffix:
        words.append(suffix)
    return " ".join(words)


def spelling(word):
    """One spelling for British and American forms. Both sides go through it, so it cannot cause a mismatch."""
    for pattern, to in ((r"our(?=s?$|ed$|ing$|ful|hood|ly$)", "or"), (r"is(?=e[sd]?$|ing$|ation)", "iz"),
                        (r"ys(?=e[sd]?$|ing$)", "yz"), (r"tre(?=s?$)", "ter"), (r"ll(?=ed$|ing$|er$)", "l"),
                        (r"^grey", "gray"), (r"^mum(?=s?$|my$)", "mom"), (r"^okay$", "ok")):
        word = re.sub(pattern, to, word)
    return word


def tokens(text, years=False):
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"(\d),(?=\d{3})", r"\1", text)
    text = re.sub(r"(\d+)([a-z]*)", lambda m: f" {_digits(m, years)} ", text)
    text = re.sub(r"\ba (?=hundred|thousand|million)", "one ", text)
    found = re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)
    return [spelling(TITLES.get(w, w).replace("'", "")) for w in found]


def names(texts, extra=()):
    """Words written with a capital in the middle of a sentence anywhere in the story, plus `extra` words."""
    found = [w for t in texts for w in re.findall(r"(?<=[a-z,;] )[A-Z][a-z\u2019']+", t)]
    found += [w for t in texts for w in re.findall(r"(?<=\b(?:Mr|Dr)\. )[A-Z][a-z\u2019']+|(?<=\bMrs\. )[A-Z][a-z]+", t)]
    return frozenset(tokens(" ".join([*found, *extra]))) - {"i", "im", "ill", "id", "ive", "mister", "missis", "doctor"}


def _sounds_like(name, heard):
    def key(w):
        w = w.replace("ph", "f").replace("ck", "k").replace("y", "i")
        return re.sub(r"(.)\1", r"\1", w).rstrip("e")

    a, b = key(name), key(heard)
    skeleton = [re.sub(r"(?<!^)[aeiouhw]", "", w) for w in (a, b)]
    return SequenceMatcher(None, a, b).ratio() >= 0.6 or (len(skeleton[0]) > 1 and skeleton[0] == skeleton[1])


def _match(want, got, known):
    @lru_cache(maxsize=None)
    def ok(i, j):
        if i == len(want) or j == len(got):
            return i == len(want) and j == len(got)
        # one word for one, two written for one heard ("every one"), or one written for two heard
        for n, m in ((1, 1), (2, 1), (1, 2)):
            if i + n > len(want) or j + m > len(got):
                continue
            a, b = "".join(want[i:i + n]), "".join(got[j:j + m])
            same = a == b or (n == m == 1 and any(a in s and b in s for s in SAME_SOUND))
            if (same or (set(want[i:i + n]) <= known and _sounds_like(a, b))) and ok(i + n, j + m):
                return True
        return False

    return ok(0, 0)


def matches(text, heard, known=frozenset()):
    want = tokens(text)
    return any(_match(want, tokens(heard, years), known) for years in (False, True))
