from gensim.models import Word2Vec
import os

class ConlluSentences:
    def __init__(self, path):
        self.path = path

    def __iter__(self):
        sent = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    if sent:
                        yield sent
                        sent = []
                    continue
                if line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) >= 2:
                    token = parts[1].lower()
                    if "-" in parts[0] or "." in parts[0]:
                        continue
                    sent.append(token)
            if sent:
                yield sent

def main():
    input_path = r"D:\University\5_1_Subjects\NLP\Lab3\UD_English-EWT\en_ewt-ud-train.conllu"
    assert os.path.exists(input_path), f"Missing {input_path}"

    sentences = ConlluSentences(input_path)

    #model
    model = Word2Vec(vector_size=100, window=5, min_count=2, workers=4)

    print("Building vocabulary...")
    model.build_vocab(sentences)  
    print(f"Vocab built: {model.corpus_count} sentences, {len(model.wv.index_to_key)} unique tokens")

    epochs = 5
    print(f"Training for {epochs} epochs...")
    model.train(
        sentences,
        total_examples=model.corpus_count,
        epochs=epochs
    )

    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "word2vec_ewt.model")
    model.save(model_path)
    print("Saved model to", model_path)

    # test
    try:
        print("Top 5 similar to 'computer':", model.wv.most_similar("computer", topn=5))
    except KeyError:
        print("'computer' not in vocabulary")

if __name__ == "__main__":
    main()
