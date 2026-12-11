import numpy as np
class SentimentEvolutionTracker:
    def __init__(self):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        self.model=SentimentIntensityAnalyzer()
    def analyze_sentiment(self,article_text):
        s=self.model.polarity_scores(article_text); c=s['compound']; return {**s,'label':'positive' if c>=.05 else 'negative' if c<=-.05 else 'neutral'}
    def track_sentiment_over_time(self,articles_with_dates):
        import pandas as pd
        return pd.DataFrame([{'date':a['date'],'score':self.analyze_sentiment(a['text'])['compound']} for a in articles_with_dates]).groupby('date').score.mean().reset_index()
    def detect_sentiment_anomalies(self,sentiment_timeline):
        x=sentiment_timeline.copy(); s=x.score.std(); return x[(x.score-x.score.mean()).abs()>2*s] if s>0 else x.iloc[:0]
