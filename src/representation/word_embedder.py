# src/representations/word_embedder.py
import re
import numpy as np
import gensim.downloader as api

class WordEmbedder:
    def __init__(self, model_name: str = "glove-wiki-gigaword-50"):
        self.model_name = model_name
        self.model = api.load(model_name)  # tải model lần đầu (tự động)

        # vector size
        self.dim = self.model.vector_size

    def _tokenize(self, text: str):
        return re.findall(r"\w+", text.lower())

    def get_vector(self, word: str):
        word = word.lower()
        if word in self.model:
            return self.model[word]
        # OOV: trả về None hoặc zero vector tùy cần
        return None

    def get_similarity(self, word1: str, word2: str):
        w1 = word1.lower()
        w2 = word2.lower()
        if w1 in self.model and w2 in self.model:
            return float(self.model.similarity(w1, w2))
        return None

    def get_most_similar(self, word: str, top_n: int = 10):
        w = word.lower()
        if w in self.model:
            return self.model.most_similar(w, topn=top_n)
        return []

    def embed_document(self, document: str):
        tokens = self._tokenize(document)
        vecs = []
        for t in tokens:
            if t in self.model:
                vecs.append(self.model[t])
        if not vecs:
            return np.zeros(self.dim, dtype=float)
        return np.mean(np.stack(vecs, axis=0), axis=0)
