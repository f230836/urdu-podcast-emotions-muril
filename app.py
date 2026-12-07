"""Streamlit demo for the Phase 2 emotion model.

Run:  streamlit run app.py
Needs models/ (exported by Section 9 of Phase2_Emotion_Genre_Trends.ipynb). The text encoder is downloaded
from Hugging Face on first start. Input: one episode CSV with the release schema (needs `start_s` and
`transcript` or `human_transcript`), or a single piece of Urdu text.
"""
import html, json, os
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import plotly.express as px
import streamlit as st

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# ---------------------------------------------------------------------------------------------------------------
# Emotion design system: defined once, used by chips, tiles, charts and the table.
# ---------------------------------------------------------------------------------------------------------------
EMOTIONS = {
    "neutral":     {"emoji": "😐", "color": "#D6ECEB"},
    "sad":         {"emoji": "😢", "color": "#93B4E8"},
    "happy":       {"emoji": "😊", "color": "#F9C6CF"},
    "anger":       {"emoji": "😠", "color": "#E57A8A"},
    "fear":        {"emoji": "😨", "color": "#C3B1E8"},
    "disgust":     {"emoji": "🤢", "color": "#B8D8A8"},
    "surprise":    {"emoji": "😲", "color": "#F8C8A8"},
    "contempt":    {"emoji": "😒", "color": "#C5D5E8"},
    "sarcastic":   {"emoji": "😏", "color": "#E3C6F0"},
    "excited":     {"emoji": "🤩", "color": "#FFE680"},
    "sympathetic": {"emoji": "🥺", "color": "#F6D1C1"},
    "hopeful":     {"emoji": "🌈", "color": "#BFE6D0"},
}
COLOR_MAP = {k: v["color"] for k, v in EMOTIONS.items()}
INK, MUTED, GRID = "#2E2A47", "#6E6890", "rgba(124,111,216,0.12)"
URDU_FONT = "'Noto Nastaliq Urdu', serif"


def emo(e):  return EMOTIONS.get(e, {"emoji": "❔", "color": "#E6E3F2"})
def chip(e, extra=""):
    return f'<span class="chip" style="background:{emo(e)["color"]}">{emo(e)["emoji"]} {html.escape(str(e))}{extra}</span>'
def urdu(t): return f'<div class="urdu" dir="rtl" lang="ur">{html.escape(str(t))}</div>'


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@400;500;600;700&family=Noto+Nastaliq+Urdu:wght@400;600&display=swap');
html, body, .stApp, p, label, h1, h2, h3, h4, button, input {
  font-family: 'Fredoka', 'Baloo 2', system-ui, sans-serif;
}
/* keep Streamlit's icon font so icons don't render as words */
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: 'Material Symbols Rounded' !important; }
.block-container { padding-top: 2rem; max-width: 1200px; }
h1, h2, h3 { color: #2E2A47; letter-spacing: .2px; }

/* hero */
.hero { background: linear-gradient(135deg, #E9E3FF 0%, #FCE4EC 55%, #FFF4CC 100%);
        border-radius: 32px; padding: 28px 34px; margin-bottom: 18px;
        box-shadow: 0 10px 30px rgba(124,111,216,.15); position: relative; overflow: hidden; }
.hero h1 { margin: 0; font-size: 2.3rem; font-weight: 700; }
.hero p  { margin: 6px 0 0; color: #5A5478; font-size: 1.05rem; }
.hero .floaty { position: absolute; right: 26px; top: 16px; font-size: 2.6rem; letter-spacing: 6px; opacity: .9; }
.pill { display: inline-block; background: rgba(255,255,255,.75); border-radius: 999px; padding: 3px 12px;
        margin: 10px 6px 0 0; font-size: .85rem; color: #4A4468; }

/* emotion chips */
.chip { display: inline-block; border-radius: 999px; padding: 3px 12px; margin: 3px 4px 3px 0;
        font-weight: 500; font-size: .92rem; color: #2E2A47; white-space: nowrap;
        box-shadow: inset 0 -2px 0 rgba(0,0,0,.06); }
.legend { margin: 4px 0 14px; }

/* cards */
.card { background: #FFFFFF; border-radius: 24px; padding: 18px 22px; margin-bottom: 14px;
        box-shadow: 0 6px 20px rgba(46,42,71,.07); border: 2px solid #EFEBFA; }
.section { font-size: 1.3rem; font-weight: 600; margin: 18px 0 6px; }
.hint { color: #6E6890; font-size: .9rem; margin-top: -4px; }

/* Urdu everywhere: Nastaliq, right-to-left, roomy line-height */
.urdu, .stTextArea textarea { font-family: 'Noto Nastaliq Urdu', serif !important; direction: rtl;
        line-height: 2.3 !important; text-align: right; font-size: 1.05rem; }
.clip { border-left: 10px solid #ccc; }
.clip .meta { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
.clip .time { color: #6E6890; font-size: .9rem; }

/* predictions table */
.tbl-wrap { max-height: 520px; overflow: auto; border-radius: 22px; background: #FFF;
            box-shadow: 0 6px 20px rgba(46,42,71,.07); border: 2px solid #EFEBFA; }
table.pred { border-collapse: separate; border-spacing: 0; width: 100%; font-size: .92rem; }
table.pred th { position: sticky; top: 0; background: #EDE8FB; color: #2E2A47; text-align: left;
                padding: 10px 12px; font-weight: 600; z-index: 1; }
table.pred td { padding: 8px 12px; border-bottom: 1px solid #F1EEFA; vertical-align: middle; }
table.pred tr:hover td { background: #FAF8FF; }
table.pred td.urdu { min-width: 320px; }

/* widgets */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { background: #FFFFFF; border-radius: 999px; padding: 6px 18px; }
.stTabs [aria-selected="true"] { background: #E5E0FB; }
[data-testid="stFileUploaderDropzone"] { border-radius: 24px; border: 2px dashed #C9C0F2; background: #FFFFFF;
                                         padding: 1rem 1.2rem; gap: 1rem; flex-wrap: wrap; }
.stButton button, .stDownloadButton button { border-radius: 999px; font-weight: 600; }
.stProgress > div > div > div > div { background: linear-gradient(90deg, #C3B1E8, #7C6FD8); }
</style>
"""

# ---------------------------------------------------------------------------------------------------------------
# Model (unchanged logic)
# ---------------------------------------------------------------------------------------------------------------
def collapse_repeats(text, max_n=6, max_rep=1):
    """Same Whisper-loop cleaning as the notebook (Section 1.1)."""
    if not isinstance(text, str): return ""
    toks = text.split(); changed = True
    while changed:
        changed = False
        for n in range(1, max_n + 1):
            i, out = 0, []
            while i < len(toks):
                gram = toks[i:i + n]; j = i + n; reps = 1
                while toks[j:j + n] == gram and len(gram) == n:
                    j += n; reps += 1
                if reps > max_rep and len(gram) == n and reps >= 3:
                    out.extend(gram * max_rep); i = j; changed = True
                else:
                    out.append(toks[i]); i += 1
            toks = out
    return " ".join(toks)


class MLP(nn.Module):
    def __init__(self, d, c, h=256, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.1), nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, c))
    def forward(self, x): return self.net(x)


@st.cache_resource(show_spinner="🧸 Waking up the emotion model (first run only)…")
def load():
    from transformers import AutoTokenizer, AutoModel
    cfg = json.load(open(os.path.join(MODEL_DIR, "config.json"), encoding="utf-8"))
    sc = np.load(os.path.join(MODEL_DIR, "scaler.npz"))
    if cfg["kind"] == "lr":
        w = np.load(os.path.join(MODEL_DIR, "classifier.npz"))
        clf = ("lr", w["W"], w["b"])
    else:
        m = MLP(cfg["in_dim"], len(cfg["classes"]), cfg["hidden"])
        m.load_state_dict(torch.load(os.path.join(MODEL_DIR, "classifier.pt"), map_location="cpu")); m.eval()
        clf = ("mlp", m)
    tok = AutoTokenizer.from_pretrained(cfg["encoder_hf"])
    enc = AutoModel.from_pretrained(cfg["encoder_hf"]).eval()
    return cfg, sc["mean"], sc["scale"], clf, tok, enc


@torch.no_grad()
def predict(texts, bs=16, on_progress=None):
    cfg, mu, sd, clf, tok, enc = load()
    texts = [cfg["prefix"] + (collapse_repeats(t) or " ") for t in texts]
    embs = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=cfg["max_len"], return_tensors="pt")
        h = enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1).float()
        embs.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).numpy())
        if on_progress: on_progress(min(i + bs, len(texts)), len(texts))
    X = (np.concatenate(embs) - mu) / sd
    if clf[0] == "lr":
        z = X @ clf[1].T + clf[2]; P = np.exp(z - z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    else:
        P = F.softmax(clf[1](torch.tensor(X, dtype=torch.float32)), 1).numpy()
    return P


# ---------------------------------------------------------------------------------------------------------------
# Chart helpers: one look for every Plotly figure
# ---------------------------------------------------------------------------------------------------------------
def style_fig(fig, xtitle, ytitle, height=360, legend=True):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Fredoka, 'Baloo 2', sans-serif", color=INK, size=14),
        margin=dict(l=70, r=20, t=40, b=60), showlegend=legend,
        legend=dict(title="", orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#C9C0F2", font=dict(family=f"{URDU_FONT}, Fredoka", size=14, color=INK)),
        bargap=0.25,
    )
    axis = dict(gridcolor=GRID, zeroline=False, showline=True, linecolor="#C9C0F2", automargin=True,
                title_font=dict(size=15, color=INK), tickfont=dict(color=INK), title_standoff=12)
    fig.update_xaxes(title_text=xtitle, **axis)
    fig.update_yaxes(title_text=ytitle, **axis)
    return fig


def show_fig(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def wrap_urdu(t, width=48, max_lines=4):
    """Break long Urdu text into a few lines for Plotly hover boxes."""
    words, lines, cur = str(t).split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur); cur = w
            if len(lines) == max_lines: return "<br>".join(lines) + " …"
        else:
            cur = f"{cur} {w}".strip()
    return "<br>".join(lines + ([cur] if cur else []))


def fmt_time(s):
    s = float(s) if pd.notna(s) else 0.0
    return f"{int(s // 60):d}:{int(s % 60):02d}"


# ---------------------------------------------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------------------------------------------
st.set_page_config(page_title="Urdu Podcast Emotions", page_icon="🎧", layout="wide")
st.html(CSS)

if not os.path.exists(os.path.join(MODEL_DIR, "config.json")):
    st.error("😿 models/config.json not found: run the notebook (Section 9) first."); st.stop()
cfg = json.load(open(os.path.join(MODEL_DIR, "config.json"), encoding="utf-8"))
CLASSES = cfg["classes"]

st.markdown(
    f"""<div class="hero"><div class="floaty">🎧💬✨</div>
    <h1>Emotion in Urdu podcasts</h1>
    <p>Drop in an episode and see how its mood moves, clip by clip. 🌸</p>
    <span class="pill">🧠 {html.escape(cfg['encoder_hf'])}</span>
    <span class="pill">🧩 {cfg['kind'].upper()} classifier</span>
    <span class="pill">🎨 {len(CLASSES)} emotions</span>
    <span class="pill">📏 held-out macro-F1 {cfg['test_macro_f1_12']:.3f}</span></div>""",
    unsafe_allow_html=True)
st.markdown('<div class="legend">' + "".join(chip(c) for c in CLASSES) + "</div>", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["📼 Episode CSV", "✍️ Single text"])

with tab2:
    txt = st.text_area("Type or paste some Urdu text", height=150, placeholder="یہاں اردو متن لکھیں…")
    if st.button("✨ Predict", type="primary") and txt.strip():
        p = predict([txt])[0]
        s = pd.Series(p, index=CLASSES).sort_values(ascending=False)
        top = s.index[0]
        st.markdown(f'<div class="card clip" style="border-left-color:{emo(top)["color"]}">'
                    f'<span style="font-size:1.3rem">{chip(top)}</span>{urdu(txt)}</div>', unsafe_allow_html=True)
        df = s.rename("probability").rename_axis("emotion").reset_index()
        fig = px.bar(df, x="emotion", y="probability", color="emotion", color_discrete_map=COLOR_MAP)
        fig.update_traces(marker_line_width=0, hovertemplate="%{x}: %{y:.1%}<extra></extra>")
        fig.update_yaxes(tickformat=".0%")
        show_fig(style_fig(fig, "Emotion", "Probability", height=380, legend=False))

with tab1:
    up = st.file_uploader("📂 Upload an episode CSV (needs `start_s` and `transcript`)", type="csv")
    if up is not None:
        d = pd.read_csv(up)
        col = "transcript" if "transcript" in d else "human_transcript"
        missing = [c for c in ["start_s"] if c not in d] + ([] if col in d else ["transcript"])
        if missing:
            st.error(f"😿 Your CSV is missing the column(s): {', '.join(f'`{c}`' for c in missing)}. "
                     "It needs `start_s` and `transcript` (or `human_transcript`).")
            st.stop()

        bar = st.progress(0.0, text=f"🎧 Encoding {len(d)} clips…")
        P = predict(d[col].fillna("").astype(str).tolist(),
                    on_progress=lambda done, n: bar.progress(done / n, text=f"🎧 Encoding clips… {done}/{n}"))
        bar.progress(1.0, text=f"🎉 Done! {len(d)} clips encoded.")

        d["pred"] = np.array(CLASSES)[P.argmax(1)]; d["confidence"] = P.max(1)
        bin_min = cfg.get("bin_min", 5)
        d["_t"] = pd.to_numeric(d["start_s"], errors="coerce")
        d["minute_bin"] = (d["_t"] // (bin_min * 60) * bin_min).astype("Int64")

        # --- emotion mix + share per bin ---------------------------------------------------------------------
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown('<div class="section">😊 Emotion mix</div>', unsafe_allow_html=True)
            mix = d["pred"].value_counts().reindex(CLASSES, fill_value=0).rename_axis("emotion").reset_index(name="clips")
            fig = px.bar(mix, x="emotion", y="clips", color="emotion", color_discrete_map=COLOR_MAP)
            fig.update_traces(marker_line_width=0, hovertemplate="%{x}: %{y} clips<extra></extra>")
            show_fig(style_fig(fig, "Emotion", "Number of clips", height=400, legend=False))
        with c2:
            st.markdown(f'<div class="section">📊 Share of each emotion per {bin_min}-minute bin</div>',
                        unsafe_allow_html=True)
            tr = (d.dropna(subset=["minute_bin"]).groupby("minute_bin")["pred"].value_counts(normalize=True)
                  .rename("share").reset_index())
            fig = px.bar(tr, x="minute_bin", y="share", color="pred", color_discrete_map=COLOR_MAP,
                         category_orders={"pred": CLASSES}, labels={"pred": "emotion"})
            fig.update_traces(marker_line_width=0,
                              hovertemplate="minute %{x}: %{fullData.name} %{y:.0%}<extra></extra>")
            fig.update_xaxes(dtick=bin_min)
            fig.update_yaxes(tickformat=".0%")
            show_fig(style_fig(fig, f"Episode time (start of {bin_min}-minute bin, minutes)", "Share of clips", height=400))

        # --- per-clip timeline -------------------------------------------------------------------------------
        st.markdown('<div class="section">🕒 Per-clip emotion timeline</div>', unsafe_allow_html=True)
        tl = d.dropna(subset=["_t"]).copy()
        tl["minute"] = tl["_t"] / 60
        tl["hover"] = tl[col].fillna("").astype(str).map(wrap_urdu)
        tl["when"] = tl["_t"].map(fmt_time)
        fig = px.scatter(tl, x="minute", y="pred", color="pred", color_discrete_map=COLOR_MAP,
                         category_orders={"pred": CLASSES[::-1]}, custom_data=["when", "confidence", "hover"])
        fig.update_traces(marker=dict(size=11, line=dict(color="#2E2A47", width=0.6)),
                          hovertemplate="<b>%{y}</b> · %{customdata[0]} · %{customdata[1]:.0%}"
                                        "<br><br>%{customdata[2]}<extra></extra>")
        fig.update_yaxes(categoryorder="array", categoryarray=CLASSES[::-1])
        show_fig(style_fig(fig, "Minutes into episode", "Predicted emotion", height=460, legend=False))

        # --- predictions table + download --------------------------------------------------------------------
        show = [c for c in ["segment_id", "speaker", "start_s", "pred", "confidence", "llm_label", "human_label", col] if c in d]
        st.markdown('<div class="section">📋 Predictions</div>', unsafe_allow_html=True)
        st.download_button("⬇️ Download predictions (CSV)", d[show].to_csv(index=False).encode("utf-8"),
                           "predictions.csv", mime="text/csv", type="primary")

        def cell(c, v):
            if c == col: return f'<td class="urdu" dir="rtl" lang="ur">{html.escape("" if pd.isna(v) else str(v))}</td>'
            if pd.isna(v): return "<td></td>"
            if c in ("pred", "llm_label", "human_label"): return f"<td>{chip(v)}</td>"
            if c == "confidence": return f"<td>{v:.0%}</td>"
            if c == "start_s": return f"<td>{fmt_time(v)}</td>"
            return f"<td>{html.escape(str(v))}</td>"

        head = "".join(f"<th>{html.escape(c)}</th>" for c in show)
        rows = "".join("<tr>" + "".join(cell(c, r[c]) for c in show) + "</tr>" for _, r in d[show].iterrows())
        st.markdown(f'<div class="tbl-wrap"><table class="pred"><thead><tr>{head}</tr></thead>'
                    f'<tbody>{rows}</tbody></table></div>', unsafe_allow_html=True)
