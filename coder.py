import re
import os
import json
import pandas as pd
import numpy as np
from tqdm.auto import tqdm
from tenacity import retry, wait_random_exponential, stop_after_attempt
from google import genai
from google.genai import types
from openai import OpenAI
from anthropic import Anthropic
from collections import defaultdict, Counter
from prompts import OFFICIAL_TXT, SYSTEM

# gemini client
GEMINI_API_KEY = None
client = genai.Client(api_key=GEMINI_API_KEY)

# openai client
OPENAI_API_KEY = None
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# anthropic client (not used in final code)
ANTHROPIC_API_KEY = "sk-..."
anthropic_client = Anthropic(api_key=ANTHROPIC_API_KEY) 

VALID_CODES = {m.group().upper() for m in re.finditer(r'K\d{2,5}', OFFICIAL_TXT)}
PARENT_OK   = {'K02','K05','K06','K060','K0610','K08','K0810','K0819',
               'K084','K0840','K0849','K053','K0532'}
VALID_CODES |= PARENT_OK
MANUAL_FIX   = {'K01379':'K1379', 'K0148':'K148'}
EX_JSON = {"codes": ["K029", "K0510"]}
ZERO_LINE = ("Return your answer in the following format. DO NOT GIVE ANY EXPLANATION:\n"
             f"{json.dumps(EX_JSON)}\n\n")
PARENT_OK = {
    "K02", "K05", "K06", "K060", "K0610", "K08", "K0810", "K0819",
    "K084", "K0840", "K0849", "K053", "K0532"
}
MANUAL_FIX = {"K01379": "K1379", "K0148": "K148"}
CODE_RE = re.compile(r"^(K\d{2,5})\s+(.+)$")

def clean_codes(lst):
    return ";".join(sorted({MANUAL_FIX.get(c.upper(), c.upper())
                            for c in lst if c.upper() in VALID_CODES}))

def zero_prompt(note: str) -> str:
    return ZERO_LINE + "Input:\n" + note

def few_prompt(note: str, df: pd.DataFrame, k: int) -> str:
    shots = []
    for _, r in df.sample(min(k, len(df)), random_state=42).iterrows():
        shots.append("Input:\n" + r["note"] + "\n" + ZERO_LINE.strip() + "\n")
    return "\n---\n".join(shots) + "\nNow classify the following note.\n" \
           + ZERO_LINE + "Input:\n" + note

def parse_handbook(txt: str):
    code2desc = {}
    for line in txt.strip().splitlines():
        line = line.strip()
        m = CODE_RE.match(line)
        if not m: 
            continue
        code, desc = m.group(1).upper(), m.group(2).strip()
        code = MANUAL_FIX.get(code, code)
        code2desc[code] = desc

    # Parent groupings by prefix length (3 and 4 chars)
    by3 = defaultdict(list)
    by4 = defaultdict(list)
    for c in code2desc:
        if len(c) > 3:
            by3[c[:3]].append(c)
        if len(c) > 4:
            by4[c[:4]].append(c)

    # Family labels for the coarse pass: use all 3-char families present
    families = sorted(set([c[:3] for c in code2desc.keys()]))
    return code2desc, by3, by4, families

CODE2DESC, CHILDREN_L1, CHILDREN_L2, FAMILIES = parse_handbook(OFFICIAL_TXT)

VALID_CODES = set(CODE2DESC.keys()) | PARENT_OK

def clean_codes_list(codes):
    out = []
    for c in codes:
        c = c.strip().upper()
        c = MANUAL_FIX.get(c, c)
        if c in VALID_CODES:
            out.append(c)
    return sorted(set(out))

def code_family(code: str) -> str:
    return code[:3]

def _safe_json(text: str) -> dict:
    try:
        return json.loads(text)
    except Exception:
        # attempt to extract the first {...} block
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        return {}

def _cfg(temperature: float, include_thoughts: bool):
    cfg = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        response_mime_type="application/json",
        temperature=temperature,
    )
    if include_thoughts:
        cfg.thinking_config = types.ThinkingConfig(include_thoughts=True)
    return cfg

@retry(wait=wait_random_exponential(2, 8), stop=stop_after_attempt(5))
def call_gemini(prompt: str, model: str, temperature: float, include_thoughts=True):
    resp = client.models.generate_content(
        model=model,
        contents=[prompt],
        config=_cfg(temperature, include_thoughts)
    )
    text = resp.text or "{}"
    thoughts = []
    try:
        for p in resp.candidates[0].content.parts:
            if getattr(p, "thought", False):
                thoughts.append(p.text)
    except Exception:
        pass
    return _safe_json(text), "\n".join(thoughts)

@retry(wait=wait_random_exponential(2, 8), stop=stop_after_attempt(5))
def call_openai(prompt: str, model: str, temperature: float):
    response = openai_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt}
        ]
    )
    text = response.choices[0].message.content
    thought_pattern = r"\[THOUGHTS\](.*?)\[/THOUGHTS\]"
    thoughts = re.findall(thought_pattern, text, re.DOTALL)
    thought_text = "\n".join(thoughts).strip() if thoughts else ""
    text = re.sub(thought_pattern, "", text, flags=re.DOTALL).strip()
    return _safe_json(text), thought_text

@retry(wait=wait_random_exponential(2, 8), stop=stop_after_attempt(5))
def call_anthropic(prompt: str, model: str, temperature: float):
    response = anthropic_client.messages.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt}
        ],
        temperature=temperature,
        max_tokens_to_sample=5000,
    )
    text = response.completion
    thought_pattern = r"\[THOUGHTS\](.*?)\[/THOUGHTS\]"
    thoughts = re.findall(thought_pattern, text, re.DOTALL)
    thought_text = "\n".join(thoughts).strip() if thoughts else ""
    text = re.sub(thought_pattern, "", text, flags=re.DOTALL).strip()
    return _safe_json(text), thought_text

def call_model(provider: str, prompt: str, model: str, temperature: float, include_thoughts=True):
    if provider == "gemini":
        return call_gemini(prompt, model, temperature, include_thoughts)
    elif provider == "openai":
        return call_openai(prompt, model, temperature)
    elif provider == "anthropic":
        return call_anthropic(prompt, model, temperature)
    else:
        raise ValueError(f"Unknown provider: {provider}")

def coarse_prompt(note: str, families, max_pick: int = 4) -> str:
    families_str = "\n".join(f"- {f}" for f in sorted(families))
    schema = {"families":[{"code":"K02","confidence":0.82}, {"code":"K05","confidence":0.33}]}
    return (
        "Return your answer in JSON ONLY, no explanation.\n"
        f'Example:\n{json.dumps(schema)}\n\n'
        "Task:\n"
        "Given the clinical note, select the most relevant ICD-10 DENTAL *families* (3-character prefixes)\n"
        f"(at most {max_pick}). Use ONLY from this list:\n{families_str}\n\n"
        "For each selected family, provide a confidence in [0,1].\n"
        "Input note:\n" + note
    )

def fine_prompt(note: str, candidate_codes) -> str:
    # keep to a compact list: "K0252 – desc"
    lines = [f"- {c}\t{d}" for c,d in sorted(candidate_codes.items())]
    schema = {"codes":["K0252","K0510"], "confidence":{"K0252":0.72,"K0510":0.61}}
    return (
        "Return your answer in JSON ONLY, no explanation.\n"
        f'Example:\n{json.dumps(schema)}\n\n'
        "Task:\n"
        "Given the clinical note, select ALL applicable ICD-10 DENTAL CODES from the candidate list.\n"
        "Do not invent new codes. If none apply, return an empty list.\n"
        "For each chosen code, include a confidence in [0,1].\n\n"
        "Candidate codes (code\\tdescription):\n" + "\n".join(lines) + "\n\n"
        "Input note:\n" + note
    )

def coarse_select(note: str, provider: str, model: str, temperature: float, samples: int, max_pick: int):
    votes = Counter()
    confs = defaultdict(list)
    for _ in range(samples):
        prompt = coarse_prompt(note, FAMILIES, max_pick=max_pick)
        js, _ = call_model(prompt=prompt, provider=provider, model=model, temperature=temperature, include_thoughts=True)
        fams = js.get("families", [])
        for f in fams:
            code = str(f.get("code","")).upper().strip()
            if re.fullmatch(r"K\d{2}", code):
                votes[code] += 1
                c = f.get("confidence", None)
                if isinstance(c, (int,float)):
                    confs[code].append(float(c))
    # normalize to probabilities
    total = sum(votes.values()) or 1
    out = {}
    for k,v in votes.items():
        avg_conf = np.mean(confs[k]) if confs[k] else 0.5
        out[k] = 0.5*(v/total) + 0.5*avg_conf
    return out

def candidate_codes_from_families(selected_fams):
    cand = {}
    for fam in selected_fams:
        # children at 4/5 chars underneath fam; include parent if explicitly allowed
        for c in CODE2DESC:
            if c.startswith(fam) and (len(c)>3 or c in PARENT_OK):
                cand[c] = CODE2DESC[c]
    return cand

def fine_select(note: str, provider: str, model: str, temperature: float, samples: int, candidate):
    vote_counts = Counter()
    conf_sum = defaultdict(float)
    conf_seen = defaultdict(int)
    for _ in range(samples):
        prompt = fine_prompt(note, candidate)
        js, _ = call_model(prompt=prompt, provider=provider, model=model, temperature=temperature, include_thoughts=True)
        codes = js.get("codes", [])
        confd = js.get("confidence", {})
        for c in clean_codes_list(codes):
            if c not in candidate:  # guardrail
                continue
            vote_counts[c] += 1
            if isinstance(confd.get(c), (int,float)):
                conf_sum[c] += float(confd[c])
                conf_seen[c] += 1
    # aggregate
    avg_conf = {c: (conf_sum[c]/conf_seen[c] if conf_seen[c]>0 else 0.5) for c in vote_counts}
    return dict(vote_counts), avg_conf

def aggregate_scores(note: str,
                     fam_prior,
                     fine_votes,
                     fine_conf,
                     fine_samples: int,
                     alpha=0.5, beta=0.3, gamma=0.2):
    scores = {}
    for c, vc in fine_votes.items():
        vf = vc / max(1, fine_samples)
        ac = fine_conf.get(c, 0.5)
        fp = fam_prior.get(code_family(c), 0.0)
        s = alpha*vf + beta*ac + gamma*fp
        scores[c] = s
    return scores

def sigmoid(x): return 1.0/(1.0+np.exp(-x))

def logit(p):
    p = np.clip(p, 1e-6, 1-1e-6)
    return np.log(p/(1-p))

class TemperatureCalibrator:
    """Global scalar T for multi-label sigmoid(logit(raw)/T)."""
    def __init__(self, T: float = 1.0):
        self.T = T

    def fit(self, y_true: np.ndarray, raw_scores: np.ndarray, max_iter: int = 200):
        # Convert raw scores ∈ [0,1] into logits and find T to minimize BCE.
        logits = logit(np.clip(raw_scores, 1e-6, 1-1e-6))
        T = 1.0
        lr = 0.05
        for _ in range(max_iter):
            p = sigmoid(logits / T)
            grad = np.mean((p - y_true) * (logits / (T**2)))  # dL/dT
            T_new = max(0.05, min(5.0, T - lr*grad))
            if abs(T_new - T) < 1e-5:
                break
            T = T_new
        self.T = float(T)
        return self

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        logits = logit(np.clip(raw_scores, 1e-6, 1-1e-6))
        return sigmoid(logits / self.T)

    def to_json(self): return {"T": self.T}
    @staticmethod
    def from_json(obj): return TemperatureCalibrator(T=float(obj["T"]))

def choose_threshold(y_true: np.ndarray, p_cal: np.ndarray) -> float:
    # search threshold to maximize micro-F1
    from sklearn.metrics import f1_score
    best_t, best_f1 = 0.5, -1
    for t in np.linspace(0.1, 0.9, 17):
        yhat = (p_cal >= t).astype(int)
        f1 = f1_score(y_true.flatten(), yhat.flatten(), average="micro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t

def infer_one(note: str, provider: str, model: str, temperature: float,
              coarse_samples: int, fine_samples: int,
              max_families: int,
              calibrator: TemperatureCalibrator = None,
              decision_threshold: float = 0.5):
    fam_prior = coarse_select(note, provider, model, temperature, samples=coarse_samples, max_pick=max_families)
    fam_sorted = [k for k,_ in sorted(fam_prior.items(), key=lambda kv: kv[1], reverse=True)]
    selected_fams = fam_sorted[:max_families] if fam_sorted else []

    candidates = candidate_codes_from_families(selected_fams) if selected_fams else CODE2DESC
    votes, conf = fine_select(note, provider, model, temperature, samples=fine_samples, candidate=candidates)
    if not votes:
        return [], {}, {}

    raw_scores = aggregate_scores(note, fam_prior, votes, conf, fine_samples)
    codes = sorted(raw_scores.keys())
    x = np.array([raw_scores[c] for c in codes], dtype=float)[None, :]  # shape (1, N)
    if calibrator is not None:
        p = calibrator.transform(x)[0]
        keep = [codes[i] for i in range(len(codes)) if p[i] >= decision_threshold]
        proba = {codes[i]: float(p[i]) for i in range(len(codes))}
    else:
        # uncalibrated: use raw scores as probabilities
        p = x[0]
        keep = [codes[i] for i in range(len(codes)) if p[i] >= decision_threshold]
        proba = {codes[i]: float(p[i]) for i in range(len(codes))}
    return sorted(keep), raw_scores, proba

def tokens(s: str):
    return [x for x in re.split(r"[;/\\|,\s]+", str(s)) if x]

def to_multilabel_matrix(all_codes, labels_per_row) -> np.ndarray:
    idx = {c:i for i,c in enumerate(all_codes)}
    Y = np.zeros((len(labels_per_row), len(all_codes)), dtype=int)
    for r, s in enumerate(labels_per_row):
        for c in tokens(s):
            c = MANUAL_FIX.get(c.upper(), c.upper())
            if c in idx:
                Y[r, idx[c]] = 1
    return Y

def run_calibration(df, note_col, gold_col, temp, coarse_samples, fine_samples, max_families, provider, model=None):
    if model is None:
        model = "gemini-2.5-flash"
    notes = df[note_col].astype(str).tolist()
    golds = df[gold_col].astype(str).tolist()

    all_codes = sorted(CODE2DESC.keys())
    raw_list = []
    for note in tqdm(notes, desc="Calibrating", unit="note", total=len(notes)):
        fam_prior = coarse_select(note=note, temperature=temp, samples=coarse_samples, max_pick=max_families, provider=provider, model=model)
        if fam_prior:
            selected_fams = [k for k,_ in sorted(fam_prior.items(), key=lambda kv: kv[1], reverse=True)][:max_families]
            candidates = candidate_codes_from_families(selected_fams)
        else:
            candidates = CODE2DESC
        votes, conf = fine_select(note=note, temperature=temp, samples=fine_samples, candidates=candidates, provider=provider, model=model)
        raw_scores = aggregate_scores(note, fam_prior, votes, conf, fine_samples)
        # align to all_codes vector (missing → 0)
        x = np.array([raw_scores.get(c, 0.0) for c in all_codes], dtype=float)
        raw_list.append(x)

    X = np.vstack(raw_list)
    Y = to_multilabel_matrix(all_codes, golds)

    calib = TemperatureCalibrator().fit(Y, X)  # global temperature
    P = calib.transform(X)
    thr = choose_threshold(Y, P)

    with open(f"{provider}_calibration.json", "w") as f:
        json.dump({"T": calib.T, "threshold": thr, "codes": all_codes}, f, indent=2)

    return calib, thr

def run_predict(df: pd.DataFrame, note_col, temp, coarse_samples, fine_samples, max_families, provider, model=None, output_file_path=None) -> None:
    with open(f"{provider}_calibration.json", "r") as f:
        meta = json.load(f)
    calib = TemperatureCalibrator.from_json(meta)
    # all_codes = meta["codes"]
    threshold = float(meta["threshold"])

    if model is None:
        provider = "gemini"
        model = "gemini-2.5-flash" # if args.model == "flash" else "gemini-2.5-pro"

    with open("temp_predict_output.jsonl", "r") as f:
        already_done = []
        for line in f:
            obj = json.loads(line)
            already_done.append(obj["note"])

    out_rows = []
    for note in tqdm(df[note_col].astype(str).tolist(), desc="Predicting", unit="note", total=len(df)):
        if note in already_done:
            continue
        keep, raw_scores, proba = infer_one(
            note=note, provider=provider, model=model, temperature=temp, coarse_samples=coarse_samples, fine_samples=fine_samples,
            max_families=max_families, calibrator=calib, decision_threshold=threshold
        )
        out_rows.append({
            "note": note,
            "codes": "; ".join(sorted(keep)),
            "raw_json": json.dumps(raw_scores, ensure_ascii=False),
            "proba_json": json.dumps(proba, ensure_ascii=False)
        })
        with open("temp_predict_output.jsonl", "a") as f:
            f.write(json.dumps(out_rows[-1], ensure_ascii=False) + "\n")

    res = pd.DataFrame(out_rows)
    res.to_csv(output_file_path, index=False)
    print(f"Predictions saved to {output_file_path}")
    return res

# calib_subset = pd.read_csv("compare_human_to_AI_labelling_raw_full_cleaned.csv")
# calib_subset = calib_subset.sample(10)
provider = "openai"
model = "gpt-5-mini"

# if f"{provider}_calibration.json" in os.listdir("."):
#     with open(f"{provider}_calibration.json", "r") as f:
#         meta = json.load(f)
#     calib = TemperatureCalibrator.from_json(meta)
#     thr = float(meta["threshold"])
#     print(f"Loaded existing calibration: T={calib.T:.4f}, threshold={thr:.4f}")
# else:   
#     calib, thr = run_calibration(
#         calib_subset,
#         "note",
#         "Final correct coding",
#         temp=0.6,
#         coarse_samples=3,
#         fine_samples=4,
#         max_families=2,
#         provider=provider,
#         model=model
#     )
#     print(f"Calibrated T={calib.T:.4f}, threshold={thr:.4f}")

df = pd.read_csv("compare_human_to_AI_labelling_raw_full_cleaned.csv")
df = df[:100] # first 100
if "openai_known_notes_predictions_3.csv" not in os.listdir("."):
    res = run_predict(
        df,
        "note",
        temp=1.0,
        coarse_samples=2,
        fine_samples=4,
        max_families=2,
        provider=provider,
        model=model,
        output_file_path="openai_known_notes_predictions_3.csv"
    )
else:
    already_done = pd.read_csv("openai_known_notes_predictions_3.csv")
    to_be_done = df[~df["note"].isin(already_done["note"])]
    if len(to_be_done) > 0:
        res = run_predict(
            to_be_done,
            "note",
            temp=1.0,
            coarse_samples=2,
            fine_samples=4,
            max_families=2,
            provider=provider,
            model=model,
            output_file_path="openai_known_notes_predictions_3.csv"
        )
        pd.concat([already_done, res], ignore_index=True).to_csv("openai_known_notes_predictions_3.csv", index=False)
    else:
        print("All notes have already been processed.")
    