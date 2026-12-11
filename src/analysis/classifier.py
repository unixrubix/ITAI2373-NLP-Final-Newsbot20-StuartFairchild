from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
class AdvancedNewsClassifier:
    """Supervised TF-IDF classifier with probability estimates."""
    def __init__(self):
        self.model = make_pipeline(TfidfVectorizer(ngram_range=(1,2), max_features=10000, min_df=2, max_df=0.7, stop_words="english"), LogisticRegression(C=10, max_iter=1000, random_state=42))
    def train(self, X_train, y_train):
        self.model.fit(X_train,y_train)
        return self
    def predict_with_confidence(self, article_text):
        p=self.model.predict_proba([article_text])[0]
        scores=dict(zip(self.model.classes_,map(float,p)))
        return {'category':max(scores,key=scores.get),'confidence':max(scores.values()),'scores':scores}
    def explain_prediction(self, article_text):
        v,m=self.model.steps[0][1],self.model.steps[1][1]
        x=v.transform([article_text]); idx=x.indices
        label=self.model.predict([article_text])[0]
        row=list(m.classes_).index(label)
        weights=m.coef_[row if len(m.classes_)>2 else 0] * (-1 if len(m.classes_)==2 and row==0 else 1)
        return sorted([(v.get_feature_names_out()[i],float(x[0,i]*weights[i])) for i in idx],key=lambda a:abs(a[1]),reverse=True)[:10]
