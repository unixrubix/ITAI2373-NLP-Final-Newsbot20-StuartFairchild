from web.intelligence import live_topics, article_ai
from unittest.mock import patch

def test_small_corpus():
    assert live_topics(['one article'])['topics'] == {}

def test_live_topics():
    docs = [f'football team stadium goal match {i}' for i in range(10)] + [f'computer chip software processor technology {i}' for i in range(10)]
    result = live_topics(docs)
    assert set(result['topics']) == {'lda','nmf'}
    assert result['article_count'] == 20

def test_ai_fallback():
    with patch('web.intelligence.ask_json', side_effect=RuntimeError('offline')):
        assert article_ai('article')['status'] == 'unavailable'

def test_ai_success():
    with patch('web.intelligence.ask_json', return_value={'summary':'summary','themes':[]}):
        assert article_ai('article')['status'] == 'ok'
