import os
class NewsBot2Config:
    """Runtime settings; optional models are loaded on demand."""
    def __init__(self):
        self.n_topics = 10
        self.ollama_url = os.getenv('OLLAMA_URL', 'http://localhost:11434')
        self.model = os.getenv('OLLAMA_MODEL', 'qwen2.5:7b')
        self.embedding_model = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
