"""Movie posters from The Movie Database (TMDB), with a safe fallback.

MovieLens has no images. If a free TMDB API key is set in the TMDB_API_KEY
environment variable (or Streamlit secret), poster URLs are looked up and cached
in data/posters.json. Without a key the app shows styled placeholder cards.

This product uses the TMDB API but is not endorsed or certified by TMDB.
"""
import json
import os
import re
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE_PATH = Path("data") / "posters.json"
IMG_BASE = "https://image.tmdb.org/t/p/w342"
SEARCH_URL = "https://api.themoviedb.org/3/search/movie"

_lock = threading.Lock()
_cache = None
_failed = set()   # network errors this session: do not retry on every rerun


def get_key():
    key = os.environ.get("TMDB_API_KEY")
    if key:
        return key.strip()
    try:
        import streamlit as st
        return str(st.secrets.get("TMDB_API_KEY", "")).strip() or None
    except Exception:
        return None


def clean_title(title):
    """'Godfather, The (1972)' -> ('The Godfather', 1972)."""
    year = None
    m = re.search(r"\((\d{4})\)\s*$", title)
    if m:
        year = int(m.group(1))
        title = title[:m.start()].strip()
    title = re.sub(r"\s*\([^)]*\)", "", title).strip()          # drop (a.k.a. ...) parts
    m = re.match(r"^(.*), (The|A|An)$", title)
    if m:
        title = f"{m.group(2)} {m.group(1)}"
    return title, year


def _load():
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            _cache = {}
    return _cache


def _save():
    try:
        CACHE_PATH.parent.mkdir(exist_ok=True)
        CACHE_PATH.write_text(json.dumps(_cache), encoding="utf-8")
    except Exception:
        pass


def _search(query, year, key):
    params = {"query": query, "include_adult": "false"}
    if year:
        params["year"] = year
    headers = {}
    if key.startswith("eyJ"):                       # v4 read-access token
        headers["Authorization"] = f"Bearer {key}"
    else:                                           # v3 api key
        params["api_key"] = key
    req = urllib.request.Request(SEARCH_URL + "?" + urllib.parse.urlencode(params), headers=headers)
    with urllib.request.urlopen(req, timeout=4) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for hit in data.get("results", []):
        if hit.get("poster_path"):
            return IMG_BASE + hit["poster_path"]
    return ""


def lookup(title):
    """Poster URL for a MovieLens title, or None."""
    key = get_key()
    if not key:
        return None
    with _lock:
        cache = _load()
        if title in cache:
            return cache[title] or None
        if title in _failed:
            return None
    name, year = clean_title(title)
    try:
        url = _search(name, year, key)
        if not url and year:
            url = _search(name, None, key)
    except Exception:
        _failed.add(title)
        return None
    with _lock:
        _load()[title] = url
        _save()
    return url or None


def prefetch(titles):
    """Look up many titles in parallel. Returns {title: url or None}."""
    titles = list(dict.fromkeys(titles))
    if not titles or not get_key():
        return {t: None for t in titles}
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(titles, pool.map(lookup, titles)))
