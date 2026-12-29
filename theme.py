"""Look and feel: dark green theme, header, poster cards and stat panels."""
import hashlib
from html import escape

APP_TITLE = "MOVIE RECOMMENDER"
APP_SUBTITLE = "Hybrid Edition"      # change this to whatever you like

CSS = """
<style>
  .block-container { padding: 1.2rem 1.6rem 2rem 1.6rem; max-width: none; }
  section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div:first-child {
    width: 290px !important; min-width: 290px !important; max-width: 290px !important; }
  section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 1rem 1rem 2rem 1rem; }
  header[data-testid="stHeader"] { background: transparent; }

  /* ---- top bar ---- */
  .mr-header { display:flex; align-items:center; justify-content:space-between;
    padding: 10px 18px; margin-bottom: 14px; border-radius: 14px;
    background: linear-gradient(90deg, #0f1f1a, #12261f); border: 1px solid #25453a; }
  .mr-logo { display:flex; align-items:center; gap:12px; }
  .mr-logo .mark { width:42px; height:42px; border-radius:10px; display:flex; align-items:center;
    justify-content:center; font-size:22px; background: radial-gradient(circle at 30% 30%, #2fe0a0, #0d6b4c);
    box-shadow: 0 0 14px #1fbf8f55; }
  .mr-logo .name { font-weight:800; letter-spacing:.06em; font-size:1.15rem; color:#e8f3ee; line-height:1.1; }
  .mr-logo .sub { font-size:.78rem; letter-spacing:.12em; color:#7fb5a2; text-transform:uppercase; }
  .mr-user { display:flex; align-items:center; gap:10px; }
  .mr-user .avatar { width:38px; height:38px; border-radius:50%; background:#1b4a3a; border:2px solid #2fe0a0;
    display:flex; align-items:center; justify-content:center; font-weight:700; color:#e8f3ee; }
  .mr-user .who { font-weight:700; font-size:.85rem; text-transform:uppercase; letter-spacing:.05em; line-height:1.1; }
  .mr-user .role { font-size:.72rem; color:#7fb5a2; text-transform:uppercase; letter-spacing:.08em; }

  /* ---- sidebar profile + feedback ---- */
  section[data-testid="stSidebar"] { border-right: 1px solid #25453a; }
  .mr-profile { display:flex; align-items:center; gap:10px; padding:10px; margin-bottom:8px;
    border-radius:12px; background:#0f1f1a; border:1px solid #25453a; }
  .mr-profile .avatar { width:44px; height:44px; border-radius:50%; background:#1b4a3a; border:2px solid #2fe0a0;
    display:flex; align-items:center; justify-content:center; font-weight:700; font-size:1.1rem; }
  .mr-profile .nm { font-weight:700; }
  .mr-profile .rl { font-size:.75rem; color:#7fb5a2; }
  .mr-fb { padding:9px 12px; border-radius:10px; margin:6px 0; font-weight:600; }
  .mr-fb.good { background:#10382c; border:1px solid #22c58b; color:#9bf0cf; }
  .mr-fb.bad  { background:#3a2c10; border:1px solid #c58a22; color:#f0cf9b; }

  /* ---- movie cards ---- */
  .mr-card { margin-bottom:6px; }
  .mr-poster { width:100%; aspect-ratio: 2 / 3; border-radius:10px; background-size:cover;
    background-position:center; display:flex; align-items:center; justify-content:center;
    text-align:center; padding:8px; font-weight:800; font-size:.95rem; color:#ffffffcc; overflow:hidden;
    border:1px solid #25453a; }
  .mr-title { margin-top:8px; font-weight:700; font-size:.84rem; line-height:1.25; height:2.5em; overflow:hidden;
    display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; }
  .mr-chip { display:block; width:fit-content; max-width:100%; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
    margin-top:4px; padding:2px 9px; border-radius:999px; font-size:.68rem;
    background:#1a2c26; border:1px solid #2c4a3f; color:#a9cdbf; }
  div[data-testid="stVerticalBlockBorderWrapper"] { border-color:#25453a !important; border-radius:12px !important; }
  div[data-testid="stVerticalBlockBorderWrapper"] > div { padding: .55rem !important; }

  /* ---- buttons ---- */
  .stButton > button { border-radius:10px; border:1px solid #2c5a4a; background:#10241d;
    padding:.2rem .3rem; min-height:2rem; white-space:nowrap; }
  .stButton > button:hover { border-color:#2fe0a0; color:#2fe0a0; }

  /* ---- stats panel ---- */
  .mr-panel-title { font-size:.8rem; letter-spacing:.14em; text-transform:uppercase; color:#7fb5a2; margin-bottom:8px; }
  .mr-stat { padding:12px 14px; margin-bottom:10px; border-radius:12px; background:#0f1f1a; border:1px solid #25453a; }
  .mr-stat .lb { font-size:.78rem; color:#8fbfae; }
  .mr-stat .vl { font-size:1rem; font-weight:800; line-height:1.25; }
</style>
"""


def _initial(name):
    return escape((name.strip()[:1] or "?").upper())


def header_html(name, role):
    return f"""
    <div class="mr-header">
      <div class="mr-logo"><div class="mark">🎬</div>
        <div><div class="name">{escape(APP_TITLE)}</div><div class="sub">{escape(APP_SUBTITLE)}</div></div></div>
      <div class="mr-user"><div class="avatar">{_initial(name)}</div>
        <div><div class="who">{escape(name)}</div><div class="role">{escape(role)}</div></div></div>
    </div>"""


def profile_html(name, role):
    return f"""
    <div class="mr-profile"><div class="avatar">{_initial(name)}</div>
      <div><div class="nm">{escape(name)}</div><div class="rl">{escape(role)}</div></div></div>"""


def feedback_html(liked, disliked):
    noun = lambda n: "movie" if n == 1 else "movies"
    return (f'<div class="mr-fb good">👍 Liked: {liked} {noun(liked)}</div>'
            f'<div class="mr-fb bad">👎 Disliked: {disliked} {noun(disliked)}</div>')


def card_html(title, genres, poster_url):
    label = escape(title)
    if poster_url:
        poster = (f'<div class="mr-poster" role="img" aria-label="{label}" '
                  f'style="background-image:url(\'{escape(poster_url, quote=True)}\')"></div>')
    else:
        hue = int(hashlib.md5(title.encode("utf-8")).hexdigest()[:4], 16) % 360
        name = escape(title.rsplit(" (", 1)[0])
        poster = (f'<div class="mr-poster" style="background:linear-gradient(160deg,'
                  f'hsl({hue},45%,30%),hsl({(hue + 40) % 360},50%,13%))">{name}</div>')
    chip = f'<div class="mr-chip">{escape(genres)}</div>' if genres else ""
    return f'<div class="mr-card">{poster}<div class="mr-title" title="{label}">{label}</div>{chip}</div>'


def stat_html(label, value):
    return f'<div class="mr-stat"><div class="lb">{escape(label)}</div><div class="vl">{escape(str(value))}</div></div>'