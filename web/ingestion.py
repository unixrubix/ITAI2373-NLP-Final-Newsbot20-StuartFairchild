"""Retrieve public HTTP articles, rejecting private network destinations."""
import ipaddress
import socket
from urllib.parse import urlsplit, urljoin
import requests


def normalize_article_url(url):
    p = urlsplit(url)
    if p.scheme == 'http' and p.hostname in ('www3.nhk.or.jp', 'www.nhk.or.jp', 'news.web.nhk') and not p.username and not p.password and p.port in (None, 80):
        return p._replace(scheme='https', netloc=p.hostname).geturl()
    return url


def resolve_article(value):
    try:
        return _resolve_article(value)
    except requests.exceptions.Timeout as exc:
        raise ValueError('The publisher did not respond in time. Retry or paste the full article text.') from exc
    except requests.exceptions.ConnectionError as exc:
        raise ValueError('Could not connect to the publisher. Retry or paste the full article text.') from exc


def _resolve_article(value):
    value = value.strip()
    if not value:
        raise ValueError('Enter article text or a public article URL.')
    if not value.startswith(('http://', 'https://')):
        return {'text': value, 'url': None}
    url = normalize_article_url(value)
    with requests.Session() as session:
        session.trust_env = False
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        retry = Retry(total=1, connect=1, read=1, status=1,
                      allowed_methods={'GET'}, status_forcelist=(502, 503, 504),
                      backoff_factor=0.5, respect_retry_after_header=False,
                      raise_on_status=False)
        session.mount('https://', HTTPAdapter(max_retries=retry))
        session.mount('http://', HTTPAdapter(max_retries=retry))
        for _ in range(6):
            p = urlsplit(url)
            if p.scheme not in ('http', 'https') or not p.hostname or p.username or p.password or p.port not in (None, 80, 443):
                raise ValueError('Only public HTTP(S) article URLs are supported.')
            addresses = socket.getaddrinfo(p.hostname, p.port or (443 if p.scheme == 'https' else 80))
            if any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
                raise ValueError('Private network URLs are not allowed.')
            with session.get(url, timeout=(8, 35), allow_redirects=False, stream=True, headers={'User-Agent': 'NewsBot/2.0'}) as response:
                if response.is_redirect:
                    url = normalize_article_url(urljoin(url, response.headers['Location']))
                    continue
                response.raise_for_status()
                if 'html' not in response.headers.get('Content-Type', '').lower():
                    raise ValueError('URL did not return an HTML article.')
                content = bytearray()
                for chunk in response.iter_content(65536):
                    content.extend(chunk)
                    if len(content) > 5_000_000:
                        raise ValueError('Article page exceeds size limit.')
                from trafilatura import extract
                text = extract(bytes(content), include_comments=False, include_tables=False)
                if not text or (len(text.split()) < 40 and sum('\u3040' <= c <= '\u30ff' or '\u4e00' <= c <= '\u9fff' for c in text) < 120):
                    raise ValueError('Could not extract sufficient article text. Paste the article text instead.')
                return {'text': text, 'url': url}
    raise ValueError('Too many redirects.')
