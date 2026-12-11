"""Fetch fixed publisher feeds; no user-controlled feed URLs."""
import time
import calendar
from threading import Lock
import requests
import feedparser
from web.ingestion import normalize_article_url

FEEDS = {
    'bbc': 'https://feeds.bbci.co.uk/news/rss.xml',
    'fox': 'https://moxie.foxnews.com/google-publisher/latest.xml',
    'aljazeera': 'https://www.aljazeera.com/xml/rss/all.xml',
    'aristegui': 'https://editorial.aristeguinoticias.com/feed/',
    'axios': 'https://api.axios.com/feed/top/',
    'jacobin': 'https://jacobin.com/feed/',
    'breitbart': 'https://www.breitbart.com/feed/',
    'nhk': 'https://www3.nhk.or.jp/rss/news/cat0.xml',
}
_cache = {}
_lock = Lock()

def headlines(name, refresh=False, limit=3):
    if name not in FEEDS:
        raise ValueError('Unknown news source')
    with _lock:
        cached = _cache.get((name,limit))
    if cached and not refresh and time.monotonic() - cached[0] < 900:
        return cached[1]
    try:
        with requests.get(FEEDS[name], timeout=(5, 12), stream=True, headers={'User-Agent': 'NewsBot/1.3 RSS reader'}) as response:
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_content(16384):
                body.extend(chunk)
                if len(body) > 2_000_000:
                    raise ValueError('Feed too large')
        feed = feedparser.parse(bytes(body))
        rows = []
        seen = set()
        for entry in feed.entries:
            url = normalize_article_url(entry.get('link', ''))
            if not url.startswith(('https://', 'http://')) or url in seen or not entry.get('title'):
                continue
            seen.add(url)
            rows.append({'title': entry.title, 'url': url, 'published': entry.get('published', ''), 'timestamp': calendar.timegm(entry.published_parsed) if entry.get('published_parsed') else None})
            if len(rows) == limit:
                break
        if not rows:
            raise ValueError('No headlines returned by publisher')
        result = {'articles': rows, 'stale': False}
        with _lock:
            _cache[(name,limit)] = (time.monotonic(), result)
        return result
    except Exception:
        if cached:
            return {**cached[1], 'stale': True}
        raise
