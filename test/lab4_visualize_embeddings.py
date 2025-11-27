import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def load_gensim_model(path_or_name):
    try:
        from gensim.models import KeyedVectors, Word2Vec
        if os.path.exists(path_or_name):
            try:
                m = Word2Vec.load(path_or_name)
                return m.wv
            except Exception:
                return KeyedVectors.load(path_or_name)
        else:
            import gensim.downloader as api
            return api.load(path_or_name)
    except Exception as e:
        raise RuntimeError

def sample_vectors(kv, top_n=500):
    try:
        vocab = kv.index_to_key[:top_n]
    except AttributeError:
        vocab = list(kv.key_to_index.keys())[:top_n]
    vecs = np.stack([kv[w] for w in vocab])
    return vocab, vecs

def plot_2d(points, labels, title, outpath):
    plt.figure(figsize=(10,10))
    xs = points[:,0]
    ys = points[:,1]
    plt.scatter(xs, ys, s=10)
    for i, lab in enumerate(labels):
        if i % max(1, len(labels)//100) == 0:  
            plt.annotate(lab, (xs[i], ys[i]), fontsize=8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()

def main():
    model_source = "glove-wiki-gigaword-50"  
    kv = load_gensim_model(model_source)

    vocab, vecs = sample_vectors(kv, top_n=1000)

    pca = PCA(n_components=50)
    vecs_pca = pca.fit_transform(vecs)

    tsne = TSNE(n_components=2, perplexity=40, max_iter=1000, init="pca", random_state=42)
    vecs_2d = tsne.fit_transform(vecs_pca)

    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)
    outpath = os.path.join(out_dir, "embeddings_tsne.png")
    plot_2d(vecs_2d, vocab, f"t-SNE of {model_source}", outpath)

    pca2 = PCA(n_components=2)
    vecs_pca2 = pca2.fit_transform(vecs)
    outpath2 = os.path.join(out_dir, "embeddings_pca.png")
    plot_2d(vecs_pca2, vocab, f"PCA(2) of {model_source}", outpath2)

if __name__ == "__main__":
    main()
