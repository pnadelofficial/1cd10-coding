# -------------------------------------------------
# 1.  load + tidy
# -------------------------------------------------
import re
import pandas as pd
from itertools import chain
from sklearn.metrics import f1_score

CSV_PATH = "final_openai_known_notes_predictions.csv"

df = pd.read_csv(CSV_PATH)

def clean_codes(text: str) -> str:
    """Normalize separators & upper-case ⇒ 'K0510; K06011' """
    if pd.isna(text):
        return ""
    parts = re.split(r"[;/,\\|\s]+", str(text))
    parts = [p.strip().upper() for p in parts if p.strip()]
    return "; ".join(sorted(parts))

df["gold"]     = df["Final correct coding"].apply(clean_codes)
df["baseline"] = df["codes"].apply(clean_codes)

gold_list = df["gold"].tolist()
pred_list = df["baseline"].tolist()

# -------------------------------------------------
# 2.  helper: F1 at each prefix-length
# -------------------------------------------------
LEVELS = {"L1": 3, "L2": 4, "L3": 5, "L4": None}
def tokens(s):                       # one shared splitter
    return [x for x in re.split(r"[;/\\|,\s]+", s) if x]
def f1_per_level(gold, pred):
    res = {}
    for lvl, n in LEVELS.items():
        g_cut = [[c if n is None else c[:n] for c in tokens(row)] for row in gold]
        p_cut = [[c if n is None else c[:n] for c in tokens(row)] for row in pred]


        vocab = sorted(set(chain.from_iterable(g_cut + p_cut)))
        idx   = {c:i for i,c in enumerate(vocab)}

        def vec(codes):
            v = [0]*len(vocab)
            for c in codes:
                v[idx[c]] = 1
            return v

        Y_true = list(map(vec, g_cut))
        Y_pred = list(map(vec, p_cut))

        res[lvl] = {
            "micro-F1": f1_score(Y_true, Y_pred, average="micro", zero_division=0),
            "macro-F1": f1_score(Y_true, Y_pred, average="macro", zero_division=0),
        }
    return res

# -------------------------------------------------
# 3.  run & pretty-print
# -------------------------------------------------
scores = f1_per_level(gold_list, pred_list)

print("\n=== Baseline F₁ by level ===")
for lvl in ("L1","L2","L3","L4"):
    s = scores[lvl]
    print(f"{lvl}:  micro-F1 {s['micro-F1']:.3f}   macro-F1 {s['macro-F1']:.3f}")