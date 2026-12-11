import time
class NewsBot2TestSuite:
    def __init__(self,newsbot_system): self.newsbot=newsbot_system
    def test_individual_components(self):
        assert self.newsbot.classifier.predict_with_confidence(self.newsbot.articles[0])['confidence']>0
        assert self.newsbot.topic_engine.get_article_topics(self.newsbot.articles[0]); return True
    def test_integration(self): return len(self.newsbot.comprehensive_analysis(self.newsbot.articles[0]))==7
    def test_performance(self):
        start=time.perf_counter(); self.newsbot.comprehensive_analysis(self.newsbot.articles[0]); return time.perf_counter()-start
    def test_edge_cases(self):
        try: self.newsbot.comprehensive_analysis(' ')
        except ValueError: return True
        return False
