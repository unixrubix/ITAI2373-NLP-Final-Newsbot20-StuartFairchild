from web.trends import fit_topics

def test_minimum():
    assert fit_topics([])['status']=='insufficient'

def test_models():
    groups=['semiconductor chip export regulation processor silicon','football stadium player coach tournament league','hospital medicine vaccine patient clinical treatment']
    rows=[dict(english=groups[i%3]+' '+groups[i%3]+' report '+str(i),title=str(i),url='https://example.com/'+str(i),publisher='test',published=None) for i in range(60)]
    d=fit_topics(rows)
    assert d['status']=='ready'
    assert set(d['topics'])=={'lda','nmf','combined'}
    for name in ('lda','nmf'):
        assert sum(t['count'] for t in d['topics'][name])==60
    assert all(0<=t['prevalence']<=1 for t in d['topics']['combined'])

def test_concurrent_readers_and_writer(tmp_path, monkeypatch):
    from web import trends
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(trends,'DB',tmp_path/'trends.sqlite3')
    assert trends.snapshot(7)['status']=='collecting'
    trends.initialize()
    def read():
        for _ in range(30): trends.snapshot(7)
    with ThreadPoolExecutor(max_workers=5) as pool:
        readers=[pool.submit(read) for _ in range(4)]
        for i in range(60):
            url=f'https://example.com/{i}'
            trends.store({'title':str(i),'publisher':'test'},{'url':url,'text':f'article {i}'},f'article {i}')
        for f in readers: f.result()
    trends.initialize()
    assert trends.snapshot(7)['collected_count']==60
    with trends.connect() as db:
        assert db.execute('PRAGMA journal_mode').fetchone()[0]=='wal'
    import sqlite3
    import pytest
    with pytest.raises(sqlite3.ProgrammingError): db.execute('SELECT 1')
