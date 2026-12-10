"""SortSnap: Streamlit web app.

Run:  streamlit run app.py

UI only. All image validation and model calls go through classifier.py,
which wraps the existing pipeline (pipeline.run_pipeline).
The previous version of this file is kept in app_legacy_backup.py.txt.
"""
from __future__ import annotations

import html
import traceback
from pathlib import Path

import streamlit as st

import ascii_art as art
import classifier as clf

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"

st.set_page_config(
    page_title="SortSnap: Every waste has its place",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Sample photos for the example prompts. These load a real photo into the
# scanner; the result only appears after the model runs on it.
SAMPLES = {
    "soda_can": {"prompt": "Check a soda can", "file": "can_1.jpg", "material": "metal", "cols": 15},
    "paper_bag": {"prompt": "Is this paper bag recyclable?", "file": "581386633186922672.jpg", "material": "paper", "cols": 17},
    "bottle": {"prompt": "Scan a plastic bottle", "file": "bottle_1.jpg", "material": "plastic", "cols": 24},
}

HERO_MOTIFS = [  # (file, material, caption, position, cols)
    ("bottle_1.jpg", "plastic", "obj.01 — bottle", "tl", 32),
    ("can_1.jpg", "metal", "obj.02 — can", "tr", 20),
    ("581386633186922672.jpg", "paper", "obj.03 — bag", "bl", 22),
    ("bitten_banana.jpg", "organic", "obj.04 — peel", "br", 15),
]

MATERIAL_NAMES = {"plastic": "Plastic", "paper": "Paper", "metal": "Metal",
                  "glass": "Glass", "organic": "Organic", "general": "General"}


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
def load_css() -> str:  # not cached: cheap, and CSS edits show on refresh
    return (ROOT / "styles.css").read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def ascii_motif(filename: str, cols: int) -> str:
    path = ASSETS / filename
    if not path.exists():
        return ""
    try:
        return html.escape("\n".join(art.image_to_ascii(path, cols=cols)))
    except Exception:
        return ""


@st.cache_data(show_spinner=False)
def reference_metrics() -> dict:
    return clf.load_reference_metrics()


# --------------------------------------------------------------------------- #
# State + callbacks
# --------------------------------------------------------------------------- #
def init_state() -> None:
    defaults = {"ss_image": None, "ss_result": None, "ss_error": None, "ss_nonce": 0, "ss_scroll": False}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def _accept(data: bytes, name: str, source: str) -> None:
    try:
        st.session_state.ss_image = clf.load_image(data, name, source)
        st.session_state.ss_error = None
    except clf.ImageValidationError as exc:
        st.session_state.ss_error = str(exc)
    st.session_state.ss_result = None


def on_file(widget_key: str, source: str) -> None:
    f = st.session_state.get(widget_key)
    if f is None:
        return
    name = f.name if source == "upload" else "camera-capture.jpg"
    _accept(f.getvalue(), name, source)
    st.session_state.ss_nonce += 1  # fresh, empty widget next run


def load_sample(sample_id: str) -> None:
    sample = SAMPLES[sample_id]
    try:
        data = (ASSETS / sample["file"]).read_bytes()
    except OSError:
        st.session_state.ss_error = "That sample photo is missing from the assets folder."
        return
    _accept(data, sample["file"], "sample")
    st.session_state.ss_scroll = True


def reset_scan() -> None:
    st.session_state.ss_image = None
    st.session_state.ss_result = None
    st.session_state.ss_error = None
    st.session_state.ss_nonce += 1
    st.session_state.ss_scroll = True


# --------------------------------------------------------------------------- #
# Static sections
# --------------------------------------------------------------------------- #
def render_nav() -> None:
    st.html(
        """
<nav class="ss-nav" id="ss-home" aria-label="Primary">
  <a class="ss-brand" href="#ss-home" aria-label="SortSnap home"><span class="ss-mark" aria-hidden="true"></span>SortSnap</a>
  <div class="ss-nav-links">
    <a href="#ss-home">Home</a>
    <a href="#ss-how">How it works</a>
    <a href="#ss-about">About</a>
    <a class="ss-btn ss-btn--dark" href="#ss-scan">Start scanning <span aria-hidden="true">→</span></a>
  </div>
</nav>"""
    )


def render_hero() -> None:
    motifs = []
    for file, material, caption, pos, cols in HERO_MOTIFS:
        art_txt = ascii_motif(file, cols)
        if not art_txt:
            continue
        motifs.append(
            f'<figure class="ss-motif ss-motif--{pos}" style="--c:var(--{material})">'
            f'<span class="ss-motif-tag">{MATERIAL_NAMES[material]}</span>'
            f'<pre aria-hidden="true">{art_txt}</pre>'
            f"<figcaption>{caption}</figcaption></figure>"
        )
    st.html(
        f"""
<section class="ss-hero" aria-labelledby="ss-hero-title">
  <span class="ss-cross ss-cross--tl" aria-hidden="true"></span><span class="ss-cross ss-cross--tr" aria-hidden="true"></span>
  <span class="ss-cross ss-cross--bl" aria-hidden="true"></span><span class="ss-cross ss-cross--br" aria-hidden="true"></span>
  <div class="ss-hero-meta" aria-hidden="true"><span>FIG. 01 — FIELD SAMPLES</span><span>CV / SHAPE PIPELINE</span></div>
  <div class="ss-hero-copy">
    <span class="ss-eyebrow"><span class="ss-dot"></span>Computer-vision waste sorting</span>
    <h1 id="ss-hero-title" class="ss-h1">Every waste has its&nbsp;place.</h1>
    <p class="ss-tagline">Snap it. Sort it. Make a difference.</p>
    <p class="ss-lede">SortSnap uses computer vision to identify waste and help you discover the right way to dispose of it.</p>
    <div class="ss-hero-ctas">
      <a class="ss-btn ss-btn--dark ss-btn--lg" href="#ss-scan">Start scanning <span aria-hidden="true">↓</span></a>
      <a class="ss-link" href="#ss-how">How it works</a>
    </div>
  </div>
  <div class="ss-motifs" aria-hidden="true">{''.join(motifs)}</div>
</section>"""
    )


def section_head(index: str, kicker: str, title: str, sub: str = "", anchor: str = "") -> None:
    anchor_html = f'<span class="ss-anchor" id="{anchor}"></span>' if anchor else ""
    sub_html = f'<p class="ss-sub">{sub}</p>' if sub else ""
    st.html(
        f"""{anchor_html}
<header class="ss-section-head">
  <div class="ss-rule"><span class="ss-index">{index}</span><span class="ss-kicker">{kicker}</span><span class="ss-line"></span></div>
  <h2 class="ss-h2">{title}</h2>{sub_html}
</header>"""
    )


def render_how() -> None:
    section_head("03", "How it works", "Three steps from photo to bin.", anchor="ss-how")
    steps = [
        ("01", "Snap", "Take a picture or upload an image of your waste.", art.SNAP),
        ("02", "Identify", "Our computer vision model analyzes the object.", art.IDENTIFY),
        ("03", "Sort", "Discover its category and recommended disposal method.", art.SORT),
    ]
    cards = "".join(
        f"""<article class="ss-step">
  <div class="ss-step-top"><span class="ss-index">{n}</span><span class="ss-step-name">— {name.upper()}</span></div>
  <pre class="ss-step-art" aria-hidden="true">{art.pre(drawing)}</pre>
  <h3>{name}</h3><p>{text}</p>
</article>"""
        for n, name, text, drawing in steps
    )

    timing = reference_metrics().get("timing", {})

    def ms(key):
        return f"{timing[key]:.2f} ms" if key in timing else ""

    stages = [
        ("Input", "your photo", ""),
        ("Preprocess", "resize · gray · blur · CLAHE", ms("1_preprocess")),
        ("Edges", "Canny + closing", ms("2_edges")),
        ("Contour", "pick the main item", ms("3_contour")),
        ("Features", "4 shape measures", ""),
        ("Rules", "bottle / can profiles", ms("4_features+classify")),
        ("Label", "recyclable · general", ""),
    ]
    strip = "".join(
        f'<li><span class="ss-stage">{a}</span><span class="ss-stage-sub">{b}</span>'
        f'{f"<span class=ss-stage-ms>{c}</span>" if c else ""}</li>'
        for a, b, c in stages
    )
    st.html(
        f"""<div class="ss-steps">{cards}</div>
<div class="ss-pipeline" aria-label="Model pipeline">
  <div class="ss-pipeline-head"><span>Under the hood</span><span>mean time per stage, measured on the test set</span></div>
  <ol>{strip}</ol>
</div>"""
    )


def render_about() -> None:
    section_head("04", "About", "Sorting waste shouldn't be complicated.", anchor="ss-about")
    m = reference_metrics()
    acc = f"{m['accuracy'] * 100:.1f}%" if "accuracy" in m else "n/a"
    n = f"{m['n']:,}" if "n" in m else "n/a"
    speed = f"≈ {m['avg_ms']:.1f} ms" if "avg_ms" in m else "n/a"
    legend = "".join(
        f'<li style="--c:var(--{k})"><span class="ss-swatch"></span>{v}</li>' for k, v in MATERIAL_NAMES.items()
    )
    bag = ascii_motif("Black garbage bag isolated on transparent or white background, png Stock Illustration | Adobe Stock.jpg", 16)
    bag_html = (f'<figure class="ss-about-art" style="--c:var(--general)" aria-hidden="true"><pre>{bag}</pre>'
                f"<figcaption>obj.05 — general</figcaption></figure>") if bag else ""
    st.html(
        f"""
<div class="ss-about">
  <div class="ss-about-copy">
    <p class="ss-statement">SortSnap uses computer vision to make waste identification easier and encourage more responsible disposal&nbsp;habits.</p>
    <p class="ss-body">The current model is a transparent, rule-based shape classifier. It finds the main object's outline, measures its geometry, and checks it against bottle and can profiles tuned on the Kaggle <em>Garbage Classification</em> dataset. Rigid containers (plastic, metal, glass) are labelled <strong>recyclable</strong>. Everything else, including paper and cardboard, is labelled <strong>general</strong>.</p>
    <ul class="ss-legend" aria-label="Material colour key">{legend}</ul>
  </div>
  <aside class="ss-facts" aria-label="Model facts">
    {bag_html}
    <dl>
      <div><dt>Method</dt><dd>Canny edges, contour, 4 shape features, rules</dd></div>
      <div><dt>Output</dt><dd>Recyclable / General</dd></div>
      <div><dt>Test accuracy</dt><dd>{acc} <small>n = {n} held-out photos</small></dd></div>
      <div><dt>Speed</dt><dd>{speed} <small>per image</small></dd></div>
      <div><dt>Known limits</dt><dd>Clear plastic, busy backgrounds, several items in one photo</dd></div>
    </dl>
  </aside>
</div>
<footer class="ss-footer">
  <span class="ss-brand ss-brand--sm"><span class="ss-mark" aria-hidden="true"></span>SortSnap</span>
  <span>Snap it. Sort it. Make a difference.</span>
  <span>Python · Streamlit · OpenCV</span>
</footer>"""
    )


# --------------------------------------------------------------------------- #
# Scanner
# --------------------------------------------------------------------------- #
def scanner_header(state: str) -> None:
    labels = {"idle": "Awaiting image", "preview": "Ready to analyze", "result": "Scan complete"}
    st.html(
        f"""<div class="ss-card-head">
  <span class="ss-mono">SortSnap / Scanner</span>
  <span class="ss-status-pill ss-status-pill--{state}"><span class="ss-dot"></span>{labels[state]}</span>
</div>"""
    )


def render_error() -> None:
    if st.session_state.ss_error:
        st.html(
            f'<div class="ss-alert" role="alert"><span class="ss-alert-tag">Error</span>'
            f"{html.escape(st.session_state.ss_error)}</div>"
        )


def render_idle() -> None:
    nonce = st.session_state.ss_nonce
    mode = st.segmented_control(
        "Input method",
        ["Upload", "Camera"],
        default="Upload",
        key="ss_mode",
        required=True,
        label_visibility="collapsed",
        format_func=lambda o: {"Upload": ":material/upload: Upload", "Camera": ":material/photo_camera: Camera"}[o],
    )
    if mode == "Camera":
        key = f"ss_cam_{nonce}"
        with st.container(key="ss_camera"):
            st.camera_input("Take a photo of one waste item", key=key, on_change=on_file,
                            args=(key, "camera"), label_visibility="collapsed")
        st.html('<p class="ss-fineprint">Your browser will ask for camera access. Photos are processed in memory and never saved.</p>')
    else:
        key = f"ss_upload_{nonce}"
        with st.container(key="ss_dropzone"):
            st.file_uploader("Upload a photo of one waste item", type=clf.ACCEPTED_EXTENSIONS, key=key,
                             on_change=on_file, args=(key, "upload"), label_visibility="collapsed",
                             max_upload_size=clf.MAX_UPLOAD_MB)
        st.html('<p class="ss-fineprint">Tip: one item, plain background, centred in the frame.</p>')


def render_preview(image: clf.LoadedImage) -> None:
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        with st.container(key="ss_frame"):
            st.image(image.to_pil(), width="stretch", alt=f"Preview of {image.name}")
    with right:
        source = {"upload": "Upload", "camera": "Camera", "sample": "Sample photo"}[image.source]
        st.html(
            f"""<dl class="ss-meta">
  <div><dt>File</dt><dd title="{html.escape(image.name)}">{html.escape(image.name)}</dd></div>
  <div><dt>Source</dt><dd>{source}</dd></div>
  <div><dt>Format</dt><dd>{image.fmt} · {image.size_label}</dd></div>
  <div><dt>Resolution</dt><dd>{image.width} × {image.height}px</dd></div>
</dl>"""
        )
        analyze = st.button("Analyze image", type="primary", key="ss_analyze", width="stretch",
                            icon=":material/center_focus_strong:")
        st.button("Remove image", key="ss_remove", width="stretch", on_click=reset_scan,
                  icon=":material/close:")
        replace_key = f"ss_replace_{st.session_state.ss_nonce}"
        with st.container(key="ss_replace"):
            st.file_uploader("Replace image", type=clf.ACCEPTED_EXTENSIONS, key=replace_key,
                             on_change=on_file, args=(replace_key, "upload"), label_visibility="collapsed",
                             max_upload_size=clf.MAX_UPLOAD_MB)

        if analyze:
            with st.spinner("Scanning outline…"):
                try:
                    st.session_state.ss_result = clf.analyze(image)
                    st.session_state.ss_error = None
                except Exception as exc:  # keep the UI alive if the model fails
                    traceback.print_exc()
                    st.session_state.ss_error = f"The model couldn't process this image ({type(exc).__name__}). Try another photo."
            st.session_state.ss_scroll = True
            st.rerun()


def result_card(r: clf.ScanResult) -> str:
    guide = clf.DISPOSAL_GUIDE[r.status]
    shape, shape_note = clf.PROFILE_COPY.get(r.profile, ("—", ""))
    if r.status == "no_item":
        shape, shape_note = "Nothing detected", "No outline was large enough to treat as an item."
    m = reference_metrics()

    if r.confidence is not None:
        conf = f"{r.confidence * 100:.0f}%"
        conf_note = "Reported by the model."
    else:
        conf = "Not provided"
        conf_note = "This rule-based model outputs a label, not a probability."
        if "accuracy" in m:
            conf_note += f" Overall accuracy on held-out photos: {m['accuracy'] * 100:.1f}% (n = {m['n']:,})."

    groups = clf.LABEL_GROUPS.get(r.status)
    if groups:
        chips = "".join(f'<span class="ss-chip" style="--c:var(--{k})">{v}</span>' for k, v in groups)
        category = f'{guide["title"]}<div class="ss-chips" aria-label="Materials in this group">{chips}</div>'
    else:
        category = "—"

    steps = "".join(f"<li>{html.escape(s)}</li>" for s in guide["steps"])
    guidance_label = "Tips" if r.status == "no_item" else "Disposal guidance · local rules vary"
    return f"""
<article class="ss-result ss-result--{r.status}" aria-live="polite">
  <div class="ss-result-top"><span class="ss-mono">Scan result #{r.scan_id}</span><span class="ss-mono">{r.elapsed_ms:.1f} ms</span></div>
  <p class="ss-result-status"><span class="ss-dot"></span>{guide["title"]}</p>
  <dl class="ss-result-grid">
    <div><dt>Shape identified</dt><dd>{shape}<small>{shape_note}</small></dd></div>
    <div><dt>Category</dt><dd>{category}</dd></div>
    <div><dt>Disposal status</dt><dd>{guide["bin"]}</dd></div>
    <div><dt>Confidence</dt><dd>{conf}<small>{conf_note}</small></dd></div>
  </dl>
  <div class="ss-reco">
    <span class="ss-kicker">Recommendation</span>
    <p>{guide["recommendation"]}</p>
    <ul>{steps}</ul>
    <span class="ss-fineprint">{guidance_label}</span>
  </div>
</article>"""


def decision_trace_html(r: clf.ScanResult) -> str:
    rows = clf.decision_trace(r.features)
    if not rows:
        return ""

    def cell(ok, rule, active):
        mark = "✓" if ok else "×"
        cls = "ok" if ok else "no"
        return f'<td class="{cls}{" active" if active else ""}"><span class="ss-mark-ok">{mark}</span>{rule}</td>'

    body = "".join(
        f"""<tr><th scope="row">{row['label']}<small>{row['hint']}</small></th>
<td class="ss-val">{row['value']:.2f}</td>
{cell(row['can_ok'], row['can_rule'], r.profile == 'can')}
{cell(row['bottle_ok'], row['bottle_rule'], r.profile == 'bottle')}</tr>"""
        for row in rows
    )
    verdict = {
        "can": "Every can rule passed, so the label is recyclable.",
        "bottle": "Every bottle rule passed (can rules are checked first), so the label is recyclable.",
    }.get(r.profile, "Neither profile passed every rule, so the label is general.")
    return f"""
<div class="ss-trace">
  <div class="ss-trace-head"><span class="ss-kicker">Decision trace</span><span class="ss-mono">thresholds from config.py</span></div>
  <div class="ss-table-wrap"><table>
    <thead><tr><th scope="col">Feature</th><th scope="col">Measured</th><th scope="col">Can profile</th><th scope="col">Bottle profile</th></tr></thead>
    <tbody>{body}</tbody>
  </table></div>
  <p class="ss-trace-verdict">{verdict}</p>
</div>"""


def render_result(r: clf.ScanResult, image: clf.LoadedImage) -> None:
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        t1, t2, t3 = st.tabs(["Detection", "Edge map", "Original"])
        with t1, st.container(key="ss_frame_det"):
            st.image(r.detection_rgb, width="stretch", alt="Detected item outline and bounding box")
        with t2, st.container(key="ss_frame_edges"):
            st.image(r.edges_rgb, width="stretch", alt="Edge map produced by the model")
        with t3, st.container(key="ss_frame_orig"):
            st.image(image.to_pil(), width="stretch", alt=f"Your photo: {image.name}")
        st.html('<p class="ss-fineprint">Views show the 400px image the model works on. '
                'Detection = selected contour, bounding box and centroid.</p>')
    with right:
        st.html(result_card(r))
        st.button("Scan another item", type="primary", key="ss_again", width="stretch",
                  on_click=reset_scan, icon=":material/restart_alt:")
    st.html(decision_trace_html(r))


def side_panel() -> None:
    m = reference_metrics()
    acc = f"{m['accuracy'] * 100:.1f}%" if "accuracy" in m else "n/a"
    st.html(
        f"""<aside class="ss-panel">
  <span class="ss-kicker">For a clean scan</span>
  <ol class="ss-tips">
    <li><span>01</span>One item per photo</li>
    <li><span>02</span>Plain, contrasting background</li>
    <li><span>03</span>Centre it, fill most of the frame</li>
    <li><span>04</span>Soft light, no harsh shadow</li>
  </ol>
  <span class="ss-kicker">Model</span>
  <dl class="ss-spec">
    <div><dt>Type</dt><dd>Shape-based CV</dd></div>
    <div><dt>Labels</dt><dd>Recyclable · General</dd></div>
    <div><dt>Accuracy</dt><dd>{acc}</dd></div>
  </dl>
  <pre class="ss-panel-art" aria-hidden="true">+--[ roi ]--+
|  .-.      |
|  | |   +  |
|  '-'      |
+-----------+</pre>
</aside>"""
    )


def render_examples() -> None:
    st.html('<div class="ss-examples-head"><span class="ss-kicker">Not sure where to start?</span>'
            '<span class="ss-mono">Loads a sample photo. The model runs when you press Analyze.</span></div>')
    cols = st.columns(3, gap="medium")
    for col, (sid, s) in zip(cols, SAMPLES.items()):
        with col, st.container(key=f"ss_example_{sid}"):
            st.html(
                f"""<div class="ss-example" style="--c:var(--{s['material']})">
  <pre aria-hidden="true">{ascii_motif(s['file'], s['cols'])}</pre>
  <div><p class="ss-example-q">“{s['prompt']}”</p><span class="ss-mono">sample · {MATERIAL_NAMES[s['material']].lower()}</span></div>
</div>"""
            )
            st.button("Load sample", key=f"ss_try_{sid}", on_click=load_sample, args=(sid,),
                      width="stretch", icon=":material/arrow_forward:", icon_position="right")


def render_scanner() -> None:
    section_head("02", "Scan", "Drop it in. We'll take a look.",
                 "Upload a photo or use your camera. SortSnap finds the item's outline and tells you which bin it belongs in.",
                 anchor="ss-scan")
    image = st.session_state.ss_image
    result = st.session_state.ss_result
    state = "result" if (result and image) else "preview" if image else "idle"

    if state == "result":
        with st.container(key="ss_scanner"):
            scanner_header(state)
            render_error()
            render_result(result, image)
    else:
        main, side = st.columns([2.2, 1], gap="large")
        with main, st.container(key="ss_scanner"):
            scanner_header(state)
            render_error()
            if state == "preview":
                render_preview(image)
            else:
                render_idle()
        with side:
            side_panel()
    render_examples()


def maybe_scroll() -> None:
    if st.session_state.ss_scroll:
        st.session_state.ss_scroll = False
        st.html(
            "<script>setTimeout(function(){var el=document.getElementById('ss-scan');"
            "if(el){el.scrollIntoView({behavior:'smooth',block:'start'});}},120);</script>",
            unsafe_allow_javascript=True,
        )


# --------------------------------------------------------------------------- #
def main() -> None:
    init_state()
    st.html(f"<style>{load_css()}</style>")
    render_nav()
    render_hero()
    render_scanner()
    render_how()
    render_about()
    maybe_scroll()


main()
