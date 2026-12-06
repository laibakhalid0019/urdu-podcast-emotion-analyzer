import hashlib, html, json, os, re, time
import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
import streamlit as st
from packaging.version import Version
import core

st.set_page_config(page_title="Urdu Podcast Emotion Analyzer", page_icon="🎙️", layout="wide", initial_sidebar_state="expanded")
# `use_container_width` was replaced by `width="stretch"` in recent Streamlit versions; support both
STRETCH = {"width": "stretch"} if Version(str(st.__version__).split("+")[0]) >= Version("1.50.0") else {"use_container_width": True}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap');
.block-container {padding-top: 1.4rem; max-width: 1380px;}
footer {visibility: hidden;}
.hero {background: linear-gradient(120deg,#1b2540 0%,#38307a 50%,#7a3fb0 100%); color:#fff; padding: 30px 34px; border-radius: 20px; margin-bottom: 20px; box-shadow: 0 8px 28px rgba(60,40,120,.25);}
.hero h1 {margin:0; font-size: 2.1rem; letter-spacing:-.01em;} .hero p {margin:8px 0 0 0; opacity:.9; font-size:1.02rem; max-width: 860px;}
.badge {display:inline-block; margin: 12px 8px 0 0; padding: 3px 12px; border-radius: 999px; background: rgba(255,255,255,.16); font-size:.78rem;}
.kpi {background: rgba(128,128,170,.10); border: 1px solid rgba(128,128,170,.25); border-radius: 16px; padding: 14px 18px;}
.kpi .v {font-size: 1.65rem; font-weight: 700; line-height: 1.15;} .kpi .l {font-size: .74rem; opacity: .7; text-transform: uppercase; letter-spacing: .06em;}
.card {background: rgba(128,128,170,.08); border: 1px solid rgba(128,128,170,.22); border-radius: 16px; padding: 16px 20px; height: 100%;}
.card h4 {margin: 0 0 6px 0;}
.insight {border-left: 4px solid #7a3fb0; padding: 6px 14px; margin: 8px 0; background: rgba(122,63,176,.07); border-radius: 0 10px 10px 0;}
.urdu {font-family: 'Noto Nastaliq Urdu', serif; direction: rtl; text-align: right; line-height: 2.25; font-size: 1.15rem;}
.chip {display:inline-block; padding: 2px 11px; border-radius: 999px; color: #fff; font-size: .78rem; font-weight: 600; margin-right: 4px;}
.moment {border-left: 5px solid; padding: 10px 14px; margin: 10px 0; border-radius: 10px; background: rgba(128,128,170,.08);}
.step {font-size: 2rem; font-weight: 800; color:#7a3fb0; line-height:1;}
mark {background: #ffe08a; padding: 0 2px; border-radius: 3px;}
.stTabs [data-baseweb="tab-list"] {gap: 6px;} .stTabs [data-baseweb="tab"] {padding: 8px 14px; border-radius: 10px 10px 0 0;}
</style>""", unsafe_allow_html=True)

CLASSES = list(core.EMO_COLORS); CMAP = {**core.EMO_COLORS, "uncertain": "#CBD2D9"}
PERF = {"12-class macro-F1": "0.15", "12-class UAR": "0.14", "12-class accuracy": "60%", "always-neutral accuracy (reference)": "66%", "always-neutral macro-F1 (reference)": "0.07"}
if os.path.exists("perf.json"):          # written by the notebook for the exact exported model
    PERF = json.load(open("perf.json"))

@st.cache_resource(show_spinner="Loading the language model (one-time, ~1 min)...")
def get_bundle():
    return core.load_bundle("emotion_model.pt", "genre_model.pt", dtype=os.environ.get("APP_DTYPE", "float32"))

def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>{f"<div style=font-size:.78rem;opacity:.65>{sub}</div>" if sub else ""}</div>', unsafe_allow_html=True)
def chip(e): return f'<span class="chip" style="background:{CMAP.get(e, "#999")}">{e}</span>'
def md2html(t): return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
def style(fig, h=None):
    fig.update_layout(margin=dict(t=52, b=16, l=8, r=8), legend=dict(orientation="h", y=-0.22), font=dict(size=13))
    if h: fig.update_layout(height=h)
    return fig
def highlight(text, q):
    t = html.escape(text)
    return re.sub(re.escape(html.escape(q)), lambda m: f"<mark>{m.group(0)}</mark>", t) if q else t

TEMPLATE = pd.DataFrame({"start_s": [0, 24, 48, 72], "transcript": ["آج موسم بہت اچھا ہے اور میں بہت خوش ہوں", "یہ بات مجھے بالکل پسند نہیں آئی", "ہمیں امید ہے کہ آنے والا کل بہتر ہوگا", "ہم نے آج کے پروگرام میں کئی موضوعات پر بات کی"]})

# ------------------------------ sidebar ------------------------------
with st.sidebar:
    st.markdown("### 🎙️ Podcast Emotion Analyzer")
    source = st.radio("Data source", ["Upload CSV", "Try the demo episode"], label_visibility="collapsed")
    up = st.file_uploader("Episode CSV", type=["csv"], help="Required columns: start_s (seconds) and transcript. Optional: speaker.") if source == "Upload CSV" else None
    st.download_button("Download CSV template", TEMPLATE.to_csv(index=False).encode("utf-8-sig"), "template.csv", "text/csv")
    st.markdown("---"); st.markdown("**Display options**")
    floor = st.slider("Minimum confidence", 0.0, 0.9, 0.0, 0.05, help="Clips below this confidence are shown as 'uncertain' instead of a weak guess.")
    minutes = st.select_slider("Trend bin size (minutes)", options=[1, 2, 5, 10], value=5)
    hide_neutral = st.toggle("Hide neutral in charts", value=True)
    st.markdown("---"); st.caption("🔒 Your CSV is processed in memory and never stored.")

st.markdown("""<div class="hero"><h1>Urdu Podcast Emotion Analyzer</h1>
<p>Upload a transcribed podcast episode and see how emotion evolves over time, which moments stand out, how emotions follow each other and what the episode is about.</p>
<span class="badge">12 emotions</span><span class="badge">LaBSE multilingual embeddings</span><span class="badge">Genre detection</span><span class="badge">Trends · Transitions · Export</span></div>""", unsafe_allow_html=True)

if source == "Upload CSV" and up is None:
    c = st.columns(3)
    for col, n, t, d in zip(c, ["1", "2", "3"], ["Upload", "Analyze", "Explore"],
                            ["A CSV with one row per clip: `start_s` (seconds from the start) and `transcript` (Urdu text). A `speaker` column is optional.",
                             "Every clip is embedded with a multilingual encoder and classified into 12 emotions; the genre is predicted for the whole episode.",
                             "Emotion trends over time, the most emotional moments, transitions, speaker comparison, a searchable transcript, and CSV / HTML exports."]):
        col.markdown(f'<div class="card"><div class="step">{n}</div><h4>{t}</h4>{d}</div>', unsafe_allow_html=True)
    st.markdown(""); st.info("Choose **Try the demo episode** in the sidebar to see the app without a file, or upload your own CSV.")
    with st.expander("How reliable are the predictions?"):
        st.write("Emotion is partly carried by the voice, which a text-only model cannot hear, and human annotators themselves disagree often. "
                 "Read the results as **soft signals in aggregate** (trends, shifts), not as ground truth for a single clip.")
        st.table(pd.Series(PERF, name="held-out test episodes").to_frame())
    st.stop()

if source == "Try the demo episode":
    raw = core.demo_episode(); st.info("Demo mode: 66 short illustrative Urdu sentences written for this demo (not project data).")
else:
    try: raw = pd.read_csv(up)
    except Exception as e: st.error(f"Could not read the CSV file: {e}"); st.stop()
missing = core.validate_columns(raw)
if missing:
    st.error(f"Missing required column(s): **{', '.join(missing)}**. Your file has: {', '.join(map(str, raw.columns[:20]))}"); st.stop()
data, n_bad = core.clean_input(raw)
if n_bad: st.warning(f"{n_bad} row(s) with a non-numeric `start_s` were skipped.")
if len(data) == 0: st.error("No valid rows to analyze."); st.stop()
if len(data) > 3000: st.warning("Very long episode: processing may take several minutes on a CPU.")

key = hashlib.md5(("||".join(data["transcript"]) + str(len(data))).encode("utf-8")).hexdigest()
if st.session_state.get("key") != key:
    B = get_bundle(); bar = st.progress(0.0, text="Embedding transcripts..."); t0 = time.time()
    E = core.embed(data["transcript"].tolist(), B, progress=lambda p: bar.progress(p, text=f"Analyzing clips... {int(p*100)}%"))
    P = core.predict(E, B); genre = core.predict_genre(E, B); bar.empty()
    st.session_state.update(key=key, P=P, genre=genre, secs=time.time() - t0)
P, genre = st.session_state["P"], st.session_state["genre"]
classes = list(get_bundle()["ck"]["classes"])
data["predicted_emotion"] = [classes[i] for i in P.argmax(1)]; data["confidence"] = P.max(1).round(3)
data["second_choice"] = [classes[i] for i in np.argsort(-P, 1)[:, 1]]
data = core.apply_confidence_floor(data, classes, floor); data["minute"] = (data["start_s"] / 60).round(2)
S = core.summarize(data, classes); bullets = core.narrative(S, data, minutes)
all_cls = classes + (["uncertain"] if floor > 0 else []); shown = [c for c in all_cls if not (hide_neutral and c == "neutral")]
sp = core.speaker_mix(data, classes)
st.caption(f"✅ {len(data)} clips analysed in {st.session_state['secs']:.1f}s · predictions are soft signals, see the About tab")

names = ["📊 Overview", "⏱️ Timeline", "🔎 Explorer", "🔁 Transitions"] + (["🗣️ Speakers"] if sp is not None else []) + ["🏷️ Genre", "⬇️ Export", "ℹ️ About"]
T = dict(zip(names, st.tabs(names)))

with T["📊 Overview"]:
    k = st.columns(5)
    kpi(k[0], "Clips / minutes", f"{S['clips']} / {S['minutes']}"); kpi(k[1], "Emotional clips", f"{S['emotional_pct']}%", "non-neutral")
    kpi(k[2], "Dominant emotion", S["dominant"].title()); kpi(k[3], "Positive / negative", f"{S['positive']} / {S['negative']}"); kpi(k[4], "Emotion switches", f"{S['switch_rate_pct']}%", "of consecutive clips")
    st.markdown("#### Key insights")
    for b in bullets: st.markdown(f'<div class="insight">{md2html(b)}</div>', unsafe_allow_html=True)
    a, b_ = st.columns([1, 1.5])
    cnt = data["emotion"].value_counts().reindex(shown).dropna().reset_index(); cnt.columns = ["emotion", "clips"]
    a.plotly_chart(style(px.pie(cnt, names="emotion", values="clips", hole=0.55, color="emotion", color_discrete_map=CMAP, title="Emotion mix"), 380), **STRETCH)
    sh = core.bin_shares(data, all_cls, minutes)[shown]
    f2 = go.Figure([go.Bar(x=sh.index, y=sh[c], name=c, marker_color=CMAP[c]) for c in shown]); f2.update_layout(barmode="stack", title=f"Emotion share per {minutes}-minute bin", xaxis_title="minutes", yaxis_title="share of clips")
    b_.plotly_chart(style(f2, 380), **STRETCH)
    g = core.stretches(data, minutes, 1)
    if len(g) > 1:
        f3 = go.Figure(go.Scatter(x=g["label"], y=g["share"] * 100, mode="lines+markers", fill="tozeroy", line=dict(color="#7a3fb0", width=3)))
        f3.update_layout(title="Emotional arc: share of non-neutral clips over time (%)", yaxis_title="% emotional clips", xaxis_title="minutes"); st.plotly_chart(style(f3, 300), **STRETCH)
    st.markdown("#### Most confident emotional moments")
    for _, r in core.top_moments(data, 6).iterrows():
        st.markdown(f'<div class="moment" style="border-color:{CMAP[r.emotion]}">{chip(r.emotion)} <b>{r.start_s/60:.1f} min</b> · confidence {r.confidence:.2f}<div class="urdu">{html.escape(r.transcript)}</div></div>', unsafe_allow_html=True)

with T["⏱️ Timeline"]:
    d = data[data["emotion"].isin(shown)].copy(); d["snippet"] = d["transcript"].str.slice(0, 80)
    f4 = px.scatter(d, x="minute", y="emotion", color="emotion", size="confidence", size_max=14, hover_data={"snippet": True, "confidence": ":.2f", "minute": ":.1f", "emotion": False}, color_discrete_map=CMAP, category_orders={"emotion": shown}, title="Per-clip emotion timeline (bubble size = confidence)")
    f4.update_layout(xaxis_title="minutes from start", yaxis_title="", showlegend=False); st.plotly_chart(style(f4, 440), **STRETCH)
    win = st.slider("Smoothing window (clips)", 1, 25, 8)
    ts = pd.get_dummies(data["emotion"]).reindex(columns=shown, fill_value=0).astype(float).rolling(win, min_periods=1, center=True).mean(); ts["minute"] = data["minute"]
    f5 = go.Figure([go.Scatter(x=ts["minute"], y=ts[c], name=c, mode="lines", stackgroup="one", line=dict(width=0.5, color=CMAP[c])) for c in shown])
    f5.update_layout(title="Smoothed emotion intensity", xaxis_title="minutes", yaxis_title="share of nearby clips"); st.plotly_chart(style(f5, 380), **STRETCH)

with T["🔎 Explorer"]:
    f1, f2c, f3c = st.columns([2, 1, 2])
    pick = f1.multiselect("Emotions", all_cls, default=[c for c in classes if c != "neutral"]); mc = f2c.slider("Min confidence", 0.0, 1.0, 0.0, 0.05, key="mc"); q = f3c.text_input("Search transcript")
    v = data[data["emotion"].isin(pick) & (data["confidence"] >= mc)]
    if q: v = v[v["transcript"].str.contains(q, regex=False)]
    PAGE = 15; pages = max(1, int(np.ceil(len(v) / PAGE))); st.write(f"**{len(v)}** clips match" + (f" · page size {PAGE}" if len(v) > PAGE else ""))
    pg = st.number_input("Page", 1, pages, 1) if pages > 1 else 1
    for _, r in v.iloc[(pg - 1) * PAGE: pg * PAGE].iterrows():
        spk = f" · {html.escape(str(r['speaker']))}" if "speaker" in v.columns else ""
        st.markdown(f'{chip(r.emotion)} <b>{r.start_s/60:.1f} min</b>{spk} · conf {r.confidence:.2f} · 2nd choice: {r.second_choice}<div class="urdu">{highlight(r.transcript, q)}</div><hr style="opacity:.15">', unsafe_allow_html=True)

with T["🔁 Transitions"]:
    ign = st.toggle("Ignore neutral clips (transitions between emotional clips only)", value=False)
    seq = core.drop_neutral_sequence(data["emotion"].tolist()) if ign else data["emotion"].tolist()
    tm, rc = core.transition_matrix(seq, classes); rc = np.array(rc, copy=True)
    present = [c for i, c in enumerate(classes) if rc[i].sum() + rc[:, i].sum() > 0]
    if len(present) >= 2:
        f6 = px.imshow(tm.loc[present, present], text_auto=".2f", color_continuous_scale="Purples", zmin=0, zmax=1, labels=dict(x="next clip", y="current clip", color="P(next | current)"), title="Emotion transition probabilities (row = current emotion)")
        st.plotly_chart(style(f6, 560), **STRETCH)
        np.fill_diagonal(rc, 0); top = pd.DataFrame(rc, index=classes, columns=classes).stack().sort_values(ascending=False).head(5)
        st.markdown("**Most frequent emotion changes:** " + " · ".join(f"{chip(a)}→{chip(b)} ×{int(n)}" for (a, b), n in top.items() if n > 0), unsafe_allow_html=True)
    else: st.info("Not enough different emotions in this episode to show transitions.")
    st.caption("Rows with few clips are noisy. The model leans towards neutral, so most transitions involve it unless you ignore neutral clips.")

if sp is not None:
    with T["🗣️ Speakers"]:
        mix, tot = sp; mix = mix[[c for c in classes if c != "neutral" and mix[c].sum() > 0]]
        f7 = go.Figure([go.Bar(x=mix.index, y=mix[c] * 100, name=c, marker_color=CMAP[c]) for c in mix.columns]); f7.update_layout(barmode="stack", title="Share of each speaker's clips by emotion (%)", yaxis_title="% of the speaker's clips")
        st.plotly_chart(style(f7, 420), **STRETCH); st.dataframe(tot.rename("clips").to_frame(), **STRETCH)
        st.caption("Speaker labels come from your CSV (automatic diarization can mix speakers).")

with T["🏷️ Genre"]:
    if genre is not None:
        gg = genre.head(5).reset_index(); gg.columns = ["genre", "score"]
        st.markdown(f"### Predicted genre: **{gg.genre[0]}**")
        st.plotly_chart(style(px.bar(gg.iloc[::-1], x="score", y="genre", orientation="h", range_x=[0, 1], title="Episode-level genre scores"), 340), **STRETCH)
        st.caption("Average of clip-level probabilities over the whole episode (9 genres). Most reliable for Politics, Business, Showbiz, Religious and Health; Sports and IT had only 3 training episodes.")
    else: st.info("Genre model not installed (`genre_model.pt` not found).")

def build_report():
    figs = [f2, f4, f5]; parts = [f"<h1>Episode report</h1><p>{S['clips']} clips · {S['minutes']} min</p><ul>" + "".join(f"<li>{md2html(b)}</li>" for b in bullets) + "</ul>"]
    for i, f in enumerate(figs): parts.append(f.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False))
    return "<html><head><meta charset='utf-8'><title>Episode report</title></head><body style='font-family:sans-serif;max-width:1000px;margin:auto'>" + "".join(parts) + "</body></html>"

with T["⬇️ Export"]:
    out = data[["start_s", "transcript", "emotion", "confidence", "second_choice"] + (["speaker"] if "speaker" in data.columns else [])]
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ Predictions (CSV)", out.to_csv(index=False).encode("utf-8-sig"), "emotion_predictions.csv", "text/csv")
    c2.download_button("⬇️ Summary (JSON)", json.dumps({k_: (v_.item() if hasattr(v_, "item") else v_) for k_, v_ in S.items()}, ensure_ascii=False, indent=1).encode(), "episode_summary.json", "application/json")
    c3.download_button("⬇️ Report (HTML)", build_report().encode("utf-8"), "episode_report.html", "text/html")
    st.dataframe(out, height=380, **STRETCH)

with T["ℹ️ About"]:
    a, b = st.columns(2)
    a.markdown('<div class="card"><h4>How it works</h4>1. Each clip transcript is embedded with <b>LaBSE</b> (multilingual, 109 languages incl. Urdu), mean-pooled.<br>2. A small neural classifier predicts 12 emotions (sad, happy, disgust, surprise, fear, anger, contempt, sarcastic, neutral, excited, sympathetic, hopeful).<br>3. Predictions are aggregated into trends, transitions and an episode-level genre.<br>4. Trained on human-annotated Urdu podcast clips; episodes are split train/validation/test so test episodes were never seen.</div>', unsafe_allow_html=True)
    b.markdown('<div class="card"><h4>Limitations (please read)</h4>• Text-only: tone of voice is invisible to the model.<br>• Human annotators disagree often; emotions are subjective.<br>• Neutral clips are ~2/3 of the data, so rare emotions are hard (macro-F1 is the honest metric, not accuracy).<br>• Genre model covers 9 genres only.<br>• Use for exploring trends, not for judging individual clips.</div>', unsafe_allow_html=True)
    st.markdown("#### Measured performance of the deployed model (held-out test episodes)"); st.table(pd.Series(PERF, name="value").to_frame())
    st.caption("Course project: Deep Learning, emotion · genre · time trends in Urdu podcasts.")
