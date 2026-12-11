class ConversationalInterface:
    def __init__(self,newsbot_system): self.newsbot=newsbot_system
    def classify_intent(self,user_query):
        q=user_query.lower(); return 'summary' if 'summar' in q else 'sentiment' if any(w in q for w in ['sentiment','positive','negative']) else 'search'
    def extract_query_entities(self,user_query): return self.newsbot.entity_mapper.extract_entities(user_query)
    def process_query(self,user_query,conversation_context=None):
        intent=self.classify_intent(user_query); results=self.newsbot.search.semantic_search(user_query,self.newsbot.articles)
        if intent=='sentiment':
            for r in results: r['sentiment']=self.newsbot.sentiment_tracker.analyze_sentiment(r['text'])
            for label in ('positive','negative','neutral'):
                if label in user_query.lower(): results=[r for r in results if r['sentiment']['label']==label]
        return self.generate_response(results,intent,self.extract_query_entities(user_query))
    def generate_response(self,query_results,intent,entities):
        return {'intent':intent,'entities':entities,'sources':query_results,'answer':self.newsbot.summarizer.summarize_multiple_articles([r['text'] for r in query_results]) if query_results else 'No matching articles.'}
    def handle_follow_up(self,follow_up_query,conversation_history): return self.process_query(' '.join([str(conversation_history[-1]) if conversation_history else '',follow_up_query]))
