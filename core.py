"""Model loading, inference and analytics for the Urdu Podcast Emotion app. Pure-pandas helpers are UI independent."""
import json, os
import numpy as np, pandas as pd

EMO_COLORS = {"neutral": "#9AA5B1", "anger": "#E5484D", "happy": "#F5A524", "excited": "#FF7A1A", "hopeful": "#2BB673",
              "sad": "#3E63DD", "sympathetic": "#7C66DC", "fear": "#6E56CF", "surprise": "#12A594", "disgust": "#8B6B3E",
              "contempt": "#AD4E85", "sarcastic": "#D6409F"}
POSITIVE = {"happy", "excited", "hopeful"}; NEGATIVE = {"anger", "sad", "fear", "disgust", "contempt"}
REQUIRED = ["start_s", "transcript"]

def validate_columns(df):
    return [c for c in REQUIRED if c not in df.columns]

def clean_input(df):
    df = df.copy(); df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    n_bad = int(df["start_s"].isna().sum()); df = df.dropna(subset=["start_s"])
    df["transcript"] = df["transcript"].fillna("").astype(str).str.strip()
    return df.sort_values("start_s").reset_index(drop=True), n_bad

def apply_confidence_floor(df, classes, floor):
    """Below the floor the prediction is shown as 'uncertain' instead of a weak guess (default keeps all)."""
    d = df.copy(); d["emotion"] = d["predicted_emotion"]
    d.loc[d["confidence"] < floor, "emotion"] = "uncertain"; return d

def bin_shares(df, classes, minutes=5, col="emotion"):
    d = df.copy(); d["bin"] = (d["start_s"] // (minutes * 60)).astype(int)
    c = pd.crosstab(d["bin"], d[col]).reindex(columns=classes, fill_value=0)
    sh = c.div(c.sum(1).replace(0, 1), axis=0); sh.index = [f"{b*minutes}–{(b+1)*minutes}" for b in sh.index]; return sh

def transition_matrix(labels, classes):
    idx = {c: i for i, c in enumerate(classes)}; m = np.zeros((len(classes), len(classes)))
    a = [idx[x] for x in labels if x in idx]
    for i, j in zip(a[:-1], a[1:]): m[i, j] += 1
    rs = m.sum(1, keepdims=True); return pd.DataFrame(np.divide(m, rs, out=np.zeros_like(m), where=rs > 0), index=classes, columns=classes), m

def summarize(df, classes):
    lab = df["emotion"]; n = len(df); emo = lab[~lab.isin(["neutral", "uncertain"])]
    dom = emo.value_counts().idxmax() if len(emo) else "neutral"
    switches = int((lab.values[1:] != lab.values[:-1]).sum()) if n > 1 else 0
    # longest run of consecutive non-neutral clips
    best = cur = 0; best_end = 0
    for i, v in enumerate(lab.values):
        cur = cur + 1 if v not in ("neutral", "uncertain") else 0
        if cur > best: best, best_end = cur, i
    pos = int(lab.isin(POSITIVE).sum()); neg = int(lab.isin(NEGATIVE).sum())
    peak_bin = None
    if len(emo):
        b = (df.loc[emo.index, "start_s"] // 300).astype(int).value_counts(); peak_bin = int(b.idxmax())
    return {"clips": n, "minutes": round(df["start_s"].max() / 60, 1), "emotional_pct": round(100 * len(emo) / max(n, 1), 1),
            "dominant": dom, "positive": pos, "negative": neg, "switches": switches, "switch_rate_pct": round(100 * switches / max(n - 1, 1), 1),
            "longest_streak": best, "streak_start_min": round(df["start_s"].iloc[best_end - best + 1] / 60, 1) if best else None,
            "peak_bin": peak_bin}

def top_moments(df, k=8):
    d = df[~df["emotion"].isin(["neutral", "uncertain"])].sort_values("confidence", ascending=False).head(k)
    return d[["start_s", "emotion", "confidence", "transcript"]]

# ---------------- model (imports torch lazily so analytics stay testable) ----------------
def load_bundle(path="emotion_model.pt", genre_path="genre_model.pt", dtype="float32"):
    import torch, torch.nn as nn
    from transformers import AutoTokenizer, AutoModel
    ck = torch.load(path, map_location="cpu")
    def mk(d, n, kind, hidden, dropout):
        if kind == "lr": return nn.Linear(d, n)
        layers, prev = [], d
        for h in hidden: layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]; prev = h
        return nn.Sequential(*layers, nn.Linear(prev, n))
    clf = mk(ck["d"], len(ck["classes"]), ck["kind"], ck.get("hidden", [512, 256]), ck.get("dropout", 0.3)); clf.load_state_dict(ck["state_dict"]); clf.eval()
    rev = ck.get("enc_revision"); dt = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    tok = AutoTokenizer.from_pretrained(ck["enc"], revision=rev)
    try: enc = AutoModel.from_pretrained(ck["enc"], revision=rev, dtype=dt).eval()
    except TypeError: enc = AutoModel.from_pretrained(ck["enc"], revision=rev, torch_dtype=dt).eval()
    gen = None
    if os.path.exists(genre_path):
        g = torch.load(genre_path, map_location="cpu"); gm = mk(g["d"], len(g["classes"]), g["kind"], g.get("hidden", [512, 256]), g.get("dropout", 0.3)); gm.load_state_dict(g["state_dict"]); gm.eval(); gen = (g, gm)
    return {"ck": ck, "clf": clf, "tok": tok, "enc": enc, "genre": gen}

def embed(texts, B, progress=None, bs=16):
    import torch
    tok, enc, ck = B["tok"], B["enc"], B["ck"]
    order = np.argsort([len(t) for t in texts]); E = np.zeros((len(texts), ck["d"]), np.float32)
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=ck["max_len"], return_tensors="pt")
            h = enc(**b).last_hidden_state.float(); m = b["attention_mask"].unsqueeze(-1).float()
            E[idx] = ((h * m).sum(1) / m.sum(1).clamp(min=1)).numpy()
            if progress: progress(min(1.0, (i + bs) / len(texts)))
    return E

def predict(E, B):
    import torch
    ck = B["ck"]; X = (torch.tensor(E) - ck["mu"]) / ck["sd"]
    with torch.no_grad(): logits = B["clf"](X)
    tau = float(ck.get("logit_adjust_tau", 0.0) or 0.0)
    if tau and "train_prior" in ck: logits = logits - tau * torch.log(ck["train_prior"].clamp(min=1e-9))
    return torch.softmax(logits, 1).numpy()

def predict_genre(E, B):
    if B["genre"] is None: return None
    import torch
    g, gm = B["genre"]; X = (torch.tensor(E) - g["mu"]) / g["sd"]
    with torch.no_grad(): P = torch.softmax(gm(X), 1).numpy()
    m = P.mean(0); return pd.Series(m, index=g["classes"]).sort_values(ascending=False)


# ---------------- insights & demo (pure pandas, UI independent) ----------------
def stretches(df, minutes=5, min_clips=3):
    d = df.copy(); d["bin"] = (d["start_s"] // (minutes * 60)).astype(int); d["emo"] = ~d["emotion"].isin(["neutral", "uncertain"])
    g = d.groupby("bin").agg(n=("emo", "size"), share=("emo", "mean")); g = g[g["n"] >= min_clips]
    g["label"] = [f"{b*minutes}-{(b+1)*minutes} min" for b in g.index]; return g

def narrative(S, df, minutes=5):
    out = [f"**{S['emotional_pct']}%** of the {S['clips']} clips ({S['minutes']} min) carry a non-neutral emotion; the most frequent one is **{S['dominant']}**."]
    g = stretches(df, minutes)
    if len(g) >= 2:
        hi, lo = g["share"].idxmax(), g["share"].idxmin()
        out.append(f"The most emotional stretch is **{g.loc[hi, 'label']}** ({g.loc[hi, 'share']*100:.0f}% emotional clips); the calmest is **{g.loc[lo, 'label']}** ({g.loc[lo, 'share']*100:.0f}%).")
    if S["positive"] + S["negative"] > 0:
        tone = "more positive" if S["positive"] > S["negative"] else "more negative" if S["negative"] > S["positive"] else "evenly balanced"
        out.append(f"Tone is {tone}: {S['positive']} positive clips (happy/excited/hopeful) vs {S['negative']} negative (anger/sad/fear/disgust/contempt).")
    if S["switch_rate_pct"] > 0: out.append(f"The label changes every ~{100/S['switch_rate_pct']:.1f} clips; the longest run of consecutive emotional clips is {S['longest_streak']}.")
    return out

def speaker_mix(df, classes):
    if "speaker" not in df.columns: return None
    d = df[~df["emotion"].isin(["neutral", "uncertain"])]
    if d.empty: return None
    c = pd.crosstab(d["speaker"].astype(str), d["emotion"]).reindex(columns=classes, fill_value=0)
    tot = df.groupby(df["speaker"].astype(str)).size(); return c.div(tot.reindex(c.index), axis=0), tot

def drop_neutral_sequence(labels):
    return [x for x in labels if x not in ("neutral", "uncertain")]

DEMO_LINES = [
 ("neutral", "آج کے پروگرام میں ہم معیشت کے بارے میں بات کریں گے۔"), ("neutral", "ہمارے مہمان کا تعلق لاہور سے ہے۔"),
 ("neutral", "پچھلے سال حکومت نے نیا بجٹ پیش کیا تھا۔"), ("hopeful", "مجھے پوری امید ہے کہ آنے والا وقت بہتر ہوگا۔"),
 ("hopeful", "اگر ہم محنت کریں گے تو ایک دن ضرور کامیاب ہوں گے۔"), ("neutral", "اب ہم ایک مختصر وقفہ لیتے ہیں۔"),
 ("anger", "یہ سراسر ناانصافی ہے اور ہم اسے برداشت نہیں کریں گے۔"), ("anger", "مجھے بہت غصہ آتا ہے جب لوگ جھوٹ بولتے ہیں۔"),
 ("contempt", "ایسے لوگوں کی باتوں کو سنجیدگی سے لینا ہی بیکار ہے۔"), ("neutral", "اس کے بعد معاملہ عدالت میں چلا گیا۔"),
 ("sad", "یہ سن کر دل بہت اداس ہو گیا، بہت افسوس ہوا۔"), ("sympathetic", "ان کی مشکل دیکھ کر بہت ہمدردی محسوس ہوتی ہے۔"),
 ("sad", "ان کے جانے کے بعد گھر بالکل خالی ہو گیا ہے۔"), ("neutral", "ہم نے اس موضوع پر کئی ماہرین سے بات کی۔"),
 ("fear", "مجھے ڈر لگتا ہے کہ کہیں کچھ برا نہ ہو جائے۔"), ("surprise", "اوہ! مجھے تو یقین ہی نہیں آ رہا کہ ایسا ہوا۔"),
 ("neutral", "اگلے سوال کی طرف چلتے ہیں۔"), ("sarcastic", "واہ بھئی واہ، کیا خوب انتظام ہے، ہر چیز الٹی چل رہی ہے۔"),
 ("happy", "یہ بہت زبردست خبر ہے، میں بہت خوش ہوں!"), ("excited", "واہ! کیا کمال کی کارکردگی تھی، مزہ آ گیا۔"),
 ("happy", "ہم سب کے لیے یہ بہت خوشی کا موقع ہے۔"), ("neutral", "آخر میں آپ کا بہت شکریہ کہ آپ نے ہمیں وقت دیا۔"),
]
def demo_episode(seed=0):
    rng = np.random.RandomState(seed); t = 0.0; rows = []
    for k, (_, text) in enumerate(DEMO_LINES * 3):
        rows.append({"start_s": round(t, 1), "transcript": text, "speaker": "SPEAKER_01" if k % 3 else "SPEAKER_02"}); t += float(rng.uniform(18, 30))
    return pd.DataFrame(rows)
