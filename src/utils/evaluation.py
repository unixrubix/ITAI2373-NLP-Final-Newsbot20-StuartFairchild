from sklearn.metrics import classification_report
class NewsBot2Evaluator:
    def __init__(self,newsbot_system): self.newsbot=newsbot_system; self.results={}
    def evaluate_classification_performance(self,test_data):
        texts,labels=test_data; self.results['classification']=classification_report(labels,[self.newsbot.classifier.predict_with_confidence(t)['category'] for t in texts],output_dict=True,zero_division=0); return self.results['classification']
    def evaluate_topic_modeling_quality(self,documents):
        words=[w for i in range(self.newsbot.topic_engine.model.n_components) for w in self.newsbot.topic_engine.get_topic_words(i)]; self.results['topic_diversity']=len(set(words))/len(words); return self.results['topic_diversity']
    def evaluate_summarization_quality(self,articles_and_summaries): return [self.newsbot.summarizer.assess_summary_quality(a,s) for a,s in articles_and_summaries]
    def evaluate_user_experience(self,user_interactions): return {'count':len(user_interactions),'note':'Human ratings required'}
    def generate_evaluation_report(self): return self.results
