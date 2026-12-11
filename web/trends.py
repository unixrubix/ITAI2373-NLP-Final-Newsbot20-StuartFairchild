"""Persistent background corpus and independently evaluated topic models."""
import os, time, json, sqlite3, hashlib, logging, re
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, ENGLISH_STOP_WORDS
from sklearn.decomposition import LatentDirichletAllocation, NMF
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.pairwise import cosine_similarity

DB = Path(__file__).resolve().parents[1]/'data/live/trends.sqlite3'
MIN = 50

@contextmanager
def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    db=sqlite3.connect(DB, timeout=60)
    try:
        db.execute('PRAGMA busy_timeout=60000')
        with db:
            yield db
    finally:
        db.close()

def initialize():
    # Only the worker changes journal mode; readers never do so.
    with connect() as db:
        if db.execute('PRAGMA journal_mode').fetchone()[0].lower() != 'wal':
            db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE IF NOT EXISTS documents (url TEXT PRIMARY KEY, digest TEXT UNIQUE, title TEXT, publisher TEXT, published REAL, collected REAL, text TEXT, english TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS snapshots (period INTEGER PRIMARY KEY, payload TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS attempts (url TEXT PRIMARY KEY, attempted REAL)')

def store(row, article, english):
    text=article['text']; digest=hashlib.sha256(' '.join(text.lower().split()).encode()).hexdigest()
    with connect() as db:
        db.execute('INSERT OR IGNORE INTO documents VALUES (?,?,?,?,?,?,?,?)',(article['url'],digest,row['title'],row['publisher'],row.get('timestamp'),time.time(),text,english))

def fit_topics(rows, labeler=None):
    n=len(rows)
    if n<MIN: return {'status':'insufficient','article_count':n,'minimum':MIN,'topics':{},'message':'Collect at least 50 unique usable articles.'}
    stop=list(ENGLISH_STOP_WORDS | {'said','says','told','reported','reporting','news','article','copyright','read','click','subscribe','advertisement'})
    vec=CountVectorizer(stop_words=stop,ngram_range=(1,2),min_df=2,max_df=.85,max_features=12000)
    X=vec.fit_transform([r['english'] for r in rows]); terms=vec.get_feature_names_out(); tf=TfidfTransformer().fit_transform(X)
    binary=X.copy(); binary.data[:]=1; freq=np.asarray(binary.sum(axis=0)).ravel()
    def quality(H):
        top=np.argsort(H,axis=1)[:,-8:]; vals=[]
        for ids in top:
            co=(binary[:,ids].T@binary[:,ids]).toarray()
            for i in range(len(ids)):
                for j in range(i):
                    p=co[i,j]/n
                    vals.append(np.log(p/(freq[ids[i]]*freq[ids[j]]/n**2))/-np.log(p) if 0<p<1 else (-1 if p==0 else 0))
        return float(np.mean(vals)),len(set(top.ravel()))/top.size
    models={}; diagnostics={}
    for name,data in [('lda',X),('nmf',tf)]:
        best=None
        for k in range(3,min(12,max(4,int(np.sqrt(n))),X.shape[1],n)+1):
            def train(seed):
                m=LatentDirichletAllocation(n_components=k,max_iter=12,random_state=seed) if name=='lda' else NMF(n_components=k,init='nndsvdar',max_iter=300,random_state=seed)
                W=m.fit_transform(data); return m.components_,W
            H,W=train(42); H2,_=train(43); sim=cosine_similarity(H,H2); a,b=linear_sum_assignment(-sim); stability=float(sim[a,b].mean()); coherence,diversity=quality(H); score=coherence+.25*diversity+.25*stability
            if best is None or score>best[0]: best=(score,H,W,dict(k=k,coherence=coherence,diversity=diversity,stability=stability))
        _,H,W,diag=best; diagnostics[name]=diag; models[name]=(H,W)
    def describe(ids, words, name):
        articles=[{'title':rows[i]['title'],'url':rows[i]['url'],'publisher':rows[i]['publisher'],'date':rows[i]['published']} for i in ids]
        label=' / '.join(words[:3]); description=''; ai=False
        if labeler:
            try:
                d=labeler(words,[rows[i]['english'][:700] for i in ids[:3]])
                if isinstance(d.get('title'),str) and isinstance(d.get('description'),str): label=d['title']; description=d['description']; ai=True
            except Exception: pass
        return dict(title=label,description=description,ai_label=ai,words=words,count=len(ids),prevalence=len(ids)/n,articles=articles,model=name)
    assignments={}; output={}
    for name,(H,W) in models.items():
        valid=np.asarray(W.sum(axis=1)>0); a=np.where(valid,W.argmax(axis=1),-1); assignments[name]=a
        output[name]=[describe(np.where(a==i)[0].tolist(),terms[np.argsort(h)[-10:][::-1]].tolist(),name) for i,h in enumerate(H)]
    sim=cosine_similarity(models['lda'][0],models['nmf'][0]); a,b=linear_sum_assignment(-sim); combined=[]; used=set()
    for i,j in zip(a,b):
        if sim[i,j]<.25: continue
        ids=np.where((assignments['lda']==i)|(assignments['nmf']==j))[0].tolist(); words=list(dict.fromkeys(output['lda'][i]['words'][:5]+output['nmf'][j]['words'][:5])); d=describe(ids,words,'combined'); d['agreement']=float(sim[i,j]); combined.append(d); used.update([('lda',i),('nmf',j)])
    for name in ('lda','nmf'):
        combined.extend(t for i,t in enumerate(output[name]) if (name,i) not in used)
    output['combined']=combined
    return dict(status='ready',article_count=n,source_count=len({r['publisher'] for r in rows}),topics={k:sorted(v,key=lambda t:-t['count']) for k,v in output.items()},diagnostics=diagnostics,generated=time.time(),message='Prevalence is the share of documents assigned to a topic. Combined topics may overlap; percentages need not sum to 100%.')

def snapshot(period):
    if not DB.exists():
        return {'status':'collecting','topics':{},'collected_count':0,'message':'Waiting for trend worker initialization.'}
    with connect() as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='snapshots'").fetchone():
            return {'status':'collecting','topics':{},'collected_count':0,'message':'Waiting for trend worker initialization.'}
        row=db.execute('SELECT payload FROM snapshots WHERE period=?',(period,)).fetchone()
        count=db.execute('SELECT count(*) FROM documents WHERE coalesce(published,collected)>=?',(time.time()-period*86400,)).fetchone()[0]
    result=json.loads(row[0]) if row else {'status':'collecting','topics':{},'message':'Background collection is running; topics appear after 50 usable articles.'}
    result['collected_count']=count
    return result

def worker():
    from web.headlines import headlines, FEEDS
    from web.ingestion import resolve_article
    from src.multilingual.translator import MultilingualProcessor
    from web.intelligence import ask_json
    translator=MultilingualProcessor(); last_fit=0; last_count=0
    def reserve(row):
        with connect() as db:
            if db.execute('SELECT 1 FROM documents WHERE url=?',(row['url'],)).fetchone(): return None
            if db.execute('SELECT 1 FROM attempts WHERE url=? AND attempted>?',(row['url'],time.time()-3600)).fetchone(): return None
            db.execute('INSERT OR REPLACE INTO attempts VALUES (?,?)',(row['url'],time.time()))
        return True
    def collect(row):
        try: return row,resolve_article(row['url'])
        except Exception: return None
    def label(words,examples): return ask_json('Name this news topic concisely in English and describe it neutrally. Return title and description strings.',{'terms':words,'examples':examples})
    while True:
        try:
            initialize()
            pending=[]
            for name in FEEDS:
                try: pending.extend({**r,'publisher':name} for r in headlines(name,limit=20)['articles'])
                except Exception: logging.warning('Trend feed unavailable: %s',name)
            reserved=[]
            for row in pending:
                try:
                    if reserve(row): reserved.append(row)
                except Exception: logging.exception("Trend reservation failed: %s",row.get("url"))
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures=[pool.submit(collect,row) for row in reserved]
                for future in as_completed(futures):
                    try: item=future.result()
                    except Exception:
                        logging.exception("Trend retrieval failed")
                        continue
                    if not item: continue
                    row,article=item
                    try:
                        lang=translator.detect_language(article['text']); english=article['text'] if lang=='en' else translator.translate_text(article['text'],'en')
                        store(row,article,english)
                    except Exception: logging.warning('Trend translation/storage failed: %s',row['publisher'])
            now=time.time()
            with connect() as db:
                db.execute('DELETE FROM documents WHERE coalesce(published,collected)<?',(now-30*86400,)); db.execute('DELETE FROM attempts WHERE attempted<?',(now-86400,))
            with connect() as db:
                count=db.execute('SELECT count(*) FROM documents').fetchone()[0]
            if last_fit==0 or (now-last_fit>=21600 and abs(count-last_count)>=10):
                for period in (7,30):
                    with connect() as db:
                        db.row_factory=sqlite3.Row; rows=[dict(r) for r in db.execute('SELECT * FROM documents WHERE coalesce(published,collected)>=? ORDER BY collected DESC',(now-period*86400,))]
                    try: result=fit_topics(rows,label)
                    except Exception as e: result={'status':'error','message':str(e),'topics':{},'article_count':len(rows)}
                    with connect() as db: db.execute('INSERT OR REPLACE INTO snapshots VALUES (?,?)',(period,json.dumps(result)))
                last_fit=now if len(rows)>=MIN else 0; last_count=count
        except Exception: logging.exception('Trend worker cycle failed')
        time.sleep(900)

if __name__=='__main__': worker()
