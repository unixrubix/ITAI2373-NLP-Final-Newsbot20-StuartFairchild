import numpy as np
class SemanticSearchEngine:
    def __init__(self): self.model=None; self.documents=[]; self.matrix=None
    def encode_documents(self,documents):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model=SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
        return self.model.encode(documents,normalize_embeddings=True)
    def find_similar_articles(self,query_article,top_k=5):
        if not self.documents: return []
        if self.matrix is None: self.matrix=self.encode_documents(self.documents)
        scores=self.matrix @ self.encode_documents([query_article])[0]
        return [{'text':self.documents[i],'score':float(scores[i])} for i in np.argsort(scores)[::-1][:top_k]]
    def semantic_search(self,query_text,article_database=None):
        if article_database is not None and list(article_database)!=self.documents:
            self.documents=list(article_database); self.matrix=None
        return self.find_similar_articles(query_text)
    def cluster_similar_content(self,articles):
        from sklearn.cluster import KMeans
        return KMeans(n_clusters=min(3,len(articles)),random_state=42,n_init=10).fit_predict(self.encode_documents(articles)).tolist()
