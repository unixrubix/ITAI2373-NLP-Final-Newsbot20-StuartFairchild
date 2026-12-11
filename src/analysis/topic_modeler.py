import numpy as np
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation,NMF
class TopicDiscoveryEngine:
    def __init__(self,n_topics=10,method='lda'):
        if method not in ('lda','nmf'): raise ValueError('Choose lda or nmf')
        self.n_topics=n_topics; self.method=method
    def fit_topics(self,documents):
        self.vectorizer=(CountVectorizer if self.method=='lda' else TfidfVectorizer)(stop_words='english',max_features=5000,min_df=2)
        x=self.vectorizer.fit_transform(documents); k=min(self.n_topics,*x.shape)
        self.model=(LatentDirichletAllocation(n_components=k,random_state=42) if self.method=='lda' else NMF(n_components=k,init='nndsvda',random_state=42,max_iter=500))
        return self.model.fit_transform(x)
    def get_article_topics(self,article_text):
        p=self.model.transform(self.vectorizer.transform([article_text]))[0]; p=p/(p.sum() or 1)
        return [{'topic':i,'weight':float(w),'words':self.get_topic_words(i)} for i,w in enumerate(p)]
    def get_topic_words(self,topic_id,n_words=8):
        return self.vectorizer.get_feature_names_out()[self.model.components_[topic_id].argsort()[-n_words:][::-1]].tolist()
    def track_topic_trends(self,articles_with_dates):
        import pandas as pd
        rows=[{'date':a['date'],'topic':t['topic'],'weight':t['weight']} for a in articles_with_dates for t in self.get_article_topics(a['text'])]
        return pd.DataFrame(rows).groupby(['date','topic']).weight.mean().reset_index()
    def visualize_topics(self):
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(); ax.axis('off'); ax.table(cellText=[[i,', '.join(self.get_topic_words(i))] for i in range(self.model.n_components)],colLabels=['Topic','Top words'],loc='center'); return fig
