from config.settings import NewsBot2Config
from src.analysis.classifier import AdvancedNewsClassifier
from src.analysis.topic_modeler import TopicDiscoveryEngine
from src.analysis.sentiment_analyzer import SentimentEvolutionTracker
from src.analysis.ner_extractor import EntityRelationshipMapper
from src.language_models.summarizer import IntelligentSummarizer
from src.language_models.embeddings import SemanticSearchEngine
from src.language_models.generator import ContentEnhancer
from src.multilingual.translator import MultilingualProcessor
from src.conversation.query_processor import ConversationalInterface
class NewsBot2IntegratedSystem:
    def __init__(self,config):
        self.config=config; self.classifier=AdvancedNewsClassifier(); self.topic_engine=TopicDiscoveryEngine(config.n_topics); self.nmf=TopicDiscoveryEngine(config.n_topics,'nmf'); self.sentiment_tracker=SentimentEvolutionTracker(); self.entity_mapper=EntityRelationshipMapper(); self.summarizer=IntelligentSummarizer(); self.search=SemanticSearchEngine(); self.enhancer=ContentEnhancer(); self.multilingual=MultilingualProcessor(); self.articles=[]; self.conversation=ConversationalInterface(self)
    def fit(self,texts,labels):
        self.articles=list(texts); self.classifier.train(texts,labels); self.topic_engine.fit_topics(texts); self.nmf.fit_topics(texts); return self
    def comprehensive_analysis(self,article_text,include_topics=True):
        if not article_text.strip(): raise ValueError('Article is empty')
        lang=self.multilingual.detect_language(article_text); text=self.multilingual.translate_text(article_text) if lang not in ('en','unknown') else article_text
        return {'classification':self.classifier.predict_with_confidence(text),'sentiment':self.sentiment_tracker.analyze_sentiment(text),'entities':self.entity_mapper.extract_entities(text),**({'topics':{'lda':self.topic_engine.get_article_topics(text),'nmf':self.nmf.get_article_topics(text)}} if include_topics else {}),'summary':self.summarizer.summarize_article(text),'enhancements':self.enhancer.enhance_article(text),'language':{'detected':lang,'analysis_text':text}}
    def batch_analysis(self,articles): return [self.comprehensive_analysis(a) for a in articles]
    def query_interface(self,user_query): return self.conversation.process_query(user_query)
    def generate_insights_report(self,articles,report_type='comprehensive'): return {'type':report_type,'insights':self.enhancer.generate_insights(articles),'summary':self.summarizer.summarize_multiple_articles(articles)}
class NewsBot2System(NewsBot2IntegratedSystem):
    analyze_article=NewsBot2IntegratedSystem.comprehensive_analysis
    process_query=NewsBot2IntegratedSystem.query_interface
    generate_insights=NewsBot2IntegratedSystem.generate_insights_report
