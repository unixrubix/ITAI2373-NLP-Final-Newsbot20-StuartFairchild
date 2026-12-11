class MultilingualProcessor:
    def __init__(self): self.models={}
    def detect_language(self,text):
        from langdetect import detect,DetectorFactory
        DetectorFactory.seed=42
        try: return detect(text)
        except Exception: return 'unknown'
    def translate_text(self,text,target_language='en'):
        source=self.detect_language(text)
        if source==target_language: return text
        if source=='unknown': raise ValueError('Language unknown')
        from transformers import pipeline
        key=(source,target_language)
        if key not in self.models: self.models[key]=pipeline('translation',model=f'Helsinki-NLP/opus-mt-{source}-{target_language}')
        import re
        chunks=re.split(r'(?<=[.!?])\s+',text)
        return ' '.join(self.models[key](c,max_length=512,truncation=True)[0]['translation_text'] for c in chunks if c)
    def analyze_cross_lingual(self,articles_by_language):
        return {lang:[self.translate_text(a) for a in articles] for lang,articles in articles_by_language.items()}
    def extract_cultural_context(self,text,source_language): return {'language':source_language,'note':'Language alone does not establish regional or cultural perspective.'}
