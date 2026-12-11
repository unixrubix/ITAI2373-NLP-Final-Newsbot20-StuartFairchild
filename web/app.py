from pathlib import Path
from threading import Lock
import sqlite3
import pandas as pd
from flask import Flask, request, jsonify, render_template
from config.settings import NewsBot2Config
from src.newsbot import NewsBot2IntegratedSystem
from web.ingestion import resolve_article
from web.headlines import headlines, FEEDS
from web.intelligence import article_ai, keyphrases, live_topics, ask_answer, language_name

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024
lock = Lock()
system = None
root = Path(__file__).resolve().parents[1]
DB = root / 'data/live/articles.sqlite3'


def corpus(article=None):
    DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB) as db:
        db.execute('CREATE TABLE IF NOT EXISTS articles (text TEXT PRIMARY KEY, url TEXT)')
        if article:
            db.execute('INSERT OR REPLACE INTO articles VALUES (?, ?)', (article['text'], article['url']))
        return dict(db.execute('SELECT text, url FROM articles').fetchall())


def get_system():
    global system
    if system is None:
        d = pd.read_csv(root / 'data/raw/BBC News Train.csv')
        system = NewsBot2IntegratedSystem(NewsBot2Config())
        system.classifier.train(d.Text.tolist(), d.Category.tolist())
    return system


def analyze(article, language="en"):
    s = get_system()
    result = s.comprehensive_analysis(article['text'], include_topics=False)
    result['source'] = article
    result['ai'] = article_ai(article['text'], language)
    result['language']['output'] = language
    result['language']['nlp_language'] = 'en'
    if language != 'en':
        try:
            result['summary'] = s.multilingual.translate_text(result['summary'], language)
            result['language']['summary_language'] = language
        except Exception:
            result['language']['summary_language'] = 'en'
            result['language']['translation_warning'] = 'Extractive summary translation unavailable.'
    else:
        result['language']['summary_language'] = 'en'
    result['keyphrases'] = keyphrases(result['language']['analysis_text'], s.search)
    result['model_note'] = 'Classification uses the historical BBC corpus. AI themes use the submitted article only.'
    corpus(article)
    return result


@app.get('/')
def home():
    return render_template('dashboard.html')


@app.get('/api/headlines/<name>')
def news_headlines(name):
    if name not in FEEDS:
        return jsonify(error='Unknown news source'), 404
    try:
        return jsonify(headlines(name, request.args.get('refresh') == '1'))
    except Exception:
        app.logger.exception('Headline retrieval failed')
        return jsonify(error='Publisher feed unavailable. Try refreshing.'), 502


@app.get('/api/trends')
def trends():
    from web.trends import snapshot
    period = request.args.get('period', '7')
    if period not in ('7','30'): return jsonify(error='Invalid period'), 400
    return jsonify(snapshot(int(period)))


@app.post('/api/<action>')
def api(action):
    data = request.get_json() or {}
    text = data.get('text', '')
    try:
        language = data.get('language', 'en')
        language_name(language)
        with lock:
            if action == 'analyze':
                article = resolve_article(text)
                result = analyze(article, language)
            elif action == 'article-chat':
                article = data.get('article', '')
                history = data.get('history', [])
                if not isinstance(article, str) or not article.strip() or not isinstance(text, str) or not text.strip():
                    return jsonify(error='Analyze an article and enter a question first.'), 400
                if article not in corpus():
                    return jsonify(error='Article is not in the imported library.'), 400
                if not isinstance(history, list):
                    return jsonify(error='Invalid conversation history.'), 400
                turns = [{'role': h['role'], 'content': h['content'][:1500]} for h in history[-8:] if isinstance(h, dict) and h.get('role') in ('user','assistant') and isinstance(h.get('content'), str)]
                answer = ask_answer('Answer the latest question conversationally using only the selected article. Use prior turns only to resolve follow-up references, not as factual evidence. Acknowledge missing information. Return answer as a string.', {'article': article[:24000], 'history': turns, 'question': text[:4000]}, language=language)
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError('Invalid AI answer')
                result = {'answer': answer}
            elif action in ('search', 'chat'):
                articles = corpus()
                if not articles:
                    return jsonify(error='Analyze an article first. The BBC training corpus is excluded from live search.'), 400
                s = get_system()
                s.articles = list(articles)
                rows = s.search.semantic_search(text, s.articles)
                for row in rows:
                    row['url'] = articles.get(row['text'])
                if action == 'search':
                    result = rows
                else:
                    try:
                        answer = ask_answer('Answer the question using only the numbered sources. Cite source numbers in the answer. If evidence is insufficient say so. Return answer as a string.', {'question': text, 'sources': [{'id': i+1, 'text': r['text'][:5000]} for i,r in enumerate(rows)]}, language=language)
                        if not isinstance(answer, str): raise ValueError('Invalid answer')
                        result = {'answer': answer, 'sources': rows, 'intent': 'grounded AI answer'}
                    except Exception as exc:
                        result = {'answer': 'AI unavailable. Retrieved excerpts are shown below; no generated answer was produced.', 'sources': rows, 'intent': 'retrieval fallback', 'ai_error': str(exc)}
            elif action == 'translate':
                result = {'translation': get_system().multilingual.translate_text(resolve_article(text)['text'], data.get('target', 'en'))}
            elif action == 'topics':
                result = live_topics(list(corpus()), data.get('method', 'all'))
            elif action == 'batch':
                result = []
                for value in data.get('articles', [])[:50]:
                    article = resolve_article(value)
                    result.append(analyze(article, language))
            else:
                return jsonify(error='Unknown action'), 404
        return jsonify(result)
    except Exception as e:
        app.logger.exception('NewsBot request failed')
        return jsonify(error=str(e)), 400


if __name__ == '__main__':
    from waitress import serve
    serve(app, host='0.0.0.0', port=8080)
