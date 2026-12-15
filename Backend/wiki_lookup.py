"""Short biography text from Wikipedia's official REST API (no scraping).

Only used for public figures when enrolling them, e.g.
    python facecli.py enroll "Name" --wiki "Wikipedia_Page_Title" photo.jpg
"""
import json
import re
import urllib.error
import urllib.parse
import urllib.request

API = "https://en.wikipedia.org/api/rest_v1/page/summary/"
# Wikipedia asks API clients to identify themselves.
USER_AGENT = "JARVIS-Lite-class-project/1.0 (university course project)"


def _shorten(text, max_chars):
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    # prefer ending on a sentence boundary
    last_stop = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if last_stop >= max_chars * 0.5:
        return cut[: last_stop + 1]
    return cut.rsplit(" ", 1)[0].rstrip(",;:") + "..."


SEARCH_API = "https://en.wikipedia.org/w/rest.php/v1/search/title"


def search_title(query, limit=5, timeout=10):
    """Search Wikipedia page titles. Returns a list of {'title', 'description'} best match first."""
    url = SEARCH_API + "?" + urllib.parse.urlencode({"q": query, "limit": limit})
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
    except urllib.error.HTTPError as e:
        raise OSError(f"Wikipedia search failed (HTTP {e.code}).")
    pages = data.get("pages", [])
    if not pages:
        raise ValueError(f"No Wikipedia results for '{query}'.")
    return [{"title": p.get("title", ""), "description": (p.get("description") or "")} for p in pages]


def fetch_summary(title, max_chars=160, timeout=10):
    """Return {'title', 'url', 'text'} for a Wikipedia page title.

    'text' is a short description plus a trimmed first sentence, ready to store
    as a person's info. Raises ValueError for a missing or ambiguous page and
    OSError for network problems.
    """
    page = urllib.parse.quote(title.strip().replace(" ", "_"), safe="")
    request = urllib.request.Request(
        API + page,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise ValueError(f"No Wikipedia page found for '{title}'. Try the exact page title.")
        raise OSError(f"Wikipedia request failed (HTTP {e.code}).")

    if data.get("type") == "disambiguation":
        raise ValueError(f"'{title}' is a disambiguation page. Use the exact page title, e.g. 'Name (model)'.")

    description = (data.get("description") or "").strip()
    extract = _shorten(data.get("extract") or "", max_chars)
    parts = [p for p in (description, extract) if p]
    if not parts:
        raise ValueError(f"The Wikipedia page for '{title}' has no summary text.")

    url = (data.get("content_urls", {}).get("desktop", {}) or {}).get("page", "")
    thumb = (data.get("thumbnail") or {}).get("source", "")
    return {
        "title": data.get("title", title),
        "url": url,
        "text": "\n".join(parts),
        "image": _bigger_thumb(thumb),
    }


def _bigger_thumb(src, width=960):
    """Wikipedia thumbnails are small (about 320 px); ask for a larger standard size."""
    if not src:
        return ""
    return re.sub(r"/(\d+)px-", f"/{width}px-", src, count=1)


def download_image(url, timeout=20, max_bytes=8_000_000):
    """Download an image from Wikimedia and return its bytes. Raises OSError on failure."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = response.read(max_bytes + 1)
    except urllib.error.HTTPError as e:
        raise OSError(f"Image download failed (HTTP {e.code}).")
    if len(data) > max_bytes:
        raise OSError("Image too large.")
    return data