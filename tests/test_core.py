from src.analysis.classifier import AdvancedNewsClassifier
from src.analysis.topic_modeler import TopicDiscoveryEngine
from src.language_models.summarizer import IntelligentSummarizer

def test_classifier():
    texts=['football team wins game','football team scores goal','computer software update','computer software chip']
    c=AdvancedNewsClassifier().train(texts,['sport','sport','tech','tech'])
    assert c.predict_with_confidence('football team')['category']=='sport'

def test_topics():
    for method in ['lda','nmf']:
        t=TopicDiscoveryEngine(2,method); t.fit_topics(['football team wins','football team scores','software computer update','software computer chip']); assert len(t.get_article_topics('football'))==2

def test_summary(): assert IntelligentSummarizer().summarize_article('A short article.')=='A short article.'
