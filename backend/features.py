import math, re
from collections import Counter

COMMON = ["password", "qwerty", "admin", "welcome", "letmein", "iloveyou",
          "monkey", "dragon", "login", "abc", "pass", "user", "123456"]
SEQS = ["0123456789", "abcdefghijklmnopqrstuvwxyz", "qwertyuiop", "asdfghjkl", "zxcvbnm"]

def entropy(p):
    c = Counter(p)
    n = len(p)
    return -sum((v / n) * math.log2(v / n) for v in c.values()) if n else 0.0

def has_sequence(p, k=3):
    low = p.lower()
    for s in SEQS:
        for i in range(len(s) - k + 1):
            if s[i:i + k] in low or s[i:i + k][::-1] in low:
                return 1
    return 0

def extract(p):
    """Preprocessing: turn a raw password into a numeric feature vector."""
    n = len(p)
    low = p.lower()
    return [
        n,
        sum(c.islower() for c in p),
        sum(c.isupper() for c in p),
        sum(c.isdigit() for c in p),
        sum(not c.isalnum() for c in p),
        len(set(p)) / n if n else 0,
        entropy(p),
        int(any(w in low for w in COMMON)),
        has_sequence(p),
        int(bool(re.search(r"(.)\1{2,}", p))),          # 3+ repeated chars
        len({"l" if c.islower() else "u" if c.isupper() else "d" if c.isdigit() else "s" for c in p}),
    ]

FEATURE_NAMES = ["length", "lower", "upper", "digits", "special", "unique_ratio",
                 "entropy", "common_word", "sequence", "repeats", "char_types"]
