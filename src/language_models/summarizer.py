import numpy as np
import re
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
class IntelligentSummarizer:
    def __init__(self): pass
    def summarize_article(self,article_text,summary_type='balanced'):
        sentences=re.split(r'(?<=[.!?])\s+',article_text.strip()); sentences=[s for s in sentences if s]
        if len(sentences)<=3: return ' '.join(sentences)
        try: x=TfidfVectorizer().fit_transform(sentences)
        except ValueError: return ' '.join(sentences[:3])
        sim=cosine_similarity(x); np.fill_diagonal(sim, 0); scores=nx.pagerank(nx.from_numpy_array(sim)); ids=sorted(sorted(scores,key=scores.get,reverse=True)[:3]); return ' '.join(sentences[i] for i in ids)
    def summarize_multiple_articles(self,articles,focus_topic=None):
        return self.summarize_article(' '.join(articles))
    def generate_headlines(self,article_text): return self.summarize_article(article_text).split()[:12] and ' '.join(self.summarize_article(article_text).split()[:12])
    def assess_summary_quality(self,original_text,summary):
        return {'compression':len(summary.split())/max(1,len(original_text.split())),'word_coverage':len(set(summary.lower().split()) & set(original_text.lower().split()))/max(1,len(set(summary.lower().split())))}
