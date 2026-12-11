from collections import Counter
import re, os, requests
class ContentEnhancer:
    def __init__(self): pass
    def enhance_article(self,article_text):
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        return {'keywords':Counter(w for w in re.findall(r'\b[a-z]{3,}\b',article_text.lower()) if w not in ENGLISH_STOP_WORDS).most_common(10)}
    def generate_insights(self,articles): return self.enhance_article(' '.join(articles))
    def detect_information_gaps(self,articles,topic): return {'articles_mentioning_topic':sum(topic.lower() in a.lower() for a in articles),'total':len(articles)}
    def cross_reference_facts(self,article_text): return {'status':'unverified','note':'Independent evidence required; keyword overlap is not fact checking.'}
    def generate(self,prompt):
        r=requests.post(os.getenv('OLLAMA_URL','http://localhost:11434')+'/api/generate',json={'model':os.getenv('OLLAMA_MODEL','qwen2.5:7b'),'prompt':prompt,'stream':False},timeout=120); r.raise_for_status(); return r.json()['response']
