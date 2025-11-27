import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.representation.word_embedder import WordEmbedder

import numpy as np

def main():
    we = WordEmbedder("glove-wiki-gigaword-50")

    # Vector for 'king'
    king_vec = we.get_vector("king")
    print("king vector shape:", None if king_vec is None else king_vec.shape)

    # Similarities
    sim_king_queen = we.get_similarity("king", "queen")
    sim_king_man = we.get_similarity("king", "man")
    print("sim(king, queen):", sim_king_queen)
    print("sim(king, man):", sim_king_man)

    # 10 most similar to 'computer'
    most_similar_computer = we.get_most_similar("computer", top_n=10)
    print("most similar to 'computer':")
    for w, s in most_similar_computer:
        print(f"  {w}: {s}")

    # Embed a sentence
    sent = "The queen rules the country."
    doc_vec = we.embed_document(sent)
    print("document vector (len):", len(doc_vec))
    print("document vector (first 8 dims):", doc_vec[:8])

if __name__ == "__main__":
    main()
