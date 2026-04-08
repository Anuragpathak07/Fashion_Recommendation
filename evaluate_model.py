"""
evaluate_model.py
══════════════════════════════════════════════════════════════════
Evaluates the Fashion Recommendation System's embedding quality.

Since this is a KNN retrieval system (not a classifier), we:
  1. Load the pre-trained ResNet50 embeddings (embeddings.pkl)
  2. Use KMeans to generate pseudo-labels (simulates fashion categories)
  3. For each query, retrieve top-K neighbors and check relevance
  4. Compute standard retrieval + ranking metrics

Metrics printed:
  ✅ Self-Retrieval Accuracy
  ✅ Precision@K  (K = 1, 3, 5, 10)
  ✅ Recall@K     (K = 1, 3, 5, 10)
  ✅ F1-Score@K   (K = 1, 3, 5, 10)
  ✅ MAP@10       (Mean Average Precision)
  ✅ NDCG@5       (Normalized Discounted Cumulative Gain)
  ✅ Embedding quality stats

Run:
  python evaluate_model.py
══════════════════════════════════════════════════════════════════
"""

import pickle
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import MiniBatchKMeans

# ─── Config ───────────────────────────────────────────────────────────────────
N_CLUSTERS  = 50      # pseudo fashion categories (shirts, jeans, dresses, etc.)
SAMPLE_SIZE = 2000    # queries to evaluate; increase for more accuracy (slower)
K_VALUES    = [1, 3, 5, 10]
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ══════════════════════════════════════════════════════════════════
print()
print("╔══════════════════════════════════════════════════════════════╗")
print("║     FASHION RECOMMENDER — MODEL EVALUATION REPORT           ║")
print("╚══════════════════════════════════════════════════════════════╝")

# ─── Step 1: Load embeddings ───────────────────────────────────────────────────
print("\n▶  [1/4] Loading embeddings...")
feature_list = np.array(pickle.load(open('embeddings.pkl', 'rb')))
filenames    = pickle.load(open('filenames.pkl', 'rb'))
print(f"         ✅  {len(feature_list):,} embeddings  |  Dimension: {feature_list.shape[1]}")

# ─── Step 2: KMeans pseudo-labels ─────────────────────────────────────────────
print(f"\n▶  [2/4] Clustering into {N_CLUSTERS} pseudo-categories via KMeans...")
print(f"         (Simulates article types: shirts, jeans, dresses, bags, etc.)")
kmeans = MiniBatchKMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_SEED, n_init=3, batch_size=4096)
pseudo_labels = kmeans.fit_predict(feature_list)
_, counts = np.unique(pseudo_labels, return_counts=True)
print(f"         ✅  Avg items per cluster: {counts.mean():.0f}  |  "
      f"Min: {counts.min()}  |  Max: {counts.max()}")

# ─── Step 3: Build KNN index ──────────────────────────────────────────────────
print(f"\n▶  [3/4] Building KNN index over {len(feature_list):,} embeddings...")
max_k = max(K_VALUES) + 1   # +1 because rank-0 is the item itself
knn = NearestNeighbors(n_neighbors=max_k, algorithm='brute', metric='euclidean', n_jobs=-1)
knn.fit(feature_list)
print(f"         ✅  KNN index ready")

# ─── Step 4: Evaluate ─────────────────────────────────────────────────────────
sample_size = min(SAMPLE_SIZE, len(feature_list))
sample_idx  = np.random.choice(len(feature_list), size=sample_size, replace=False)
print(f"\n▶  [4/4] Evaluating on {sample_size:,} sample queries...\n")

sample_features = feature_list[sample_idx]
distances, indices = knn.kneighbors(sample_features)
query_labels = pseudo_labels[sample_idx]

# ── Self-Retrieval Accuracy ────────────────────────────────────────────────────
# The nearest neighbor (rank 0) of each item should be itself
self_retrieved     = (indices[:, 0] == sample_idx).sum()
self_retrieval_acc = self_retrieved / sample_size * 100

# ── Precision@K / Recall@K / F1@K ──────────────────────────────────────────────
precision_at_k, recall_at_k, f1_at_k = [], [], []

for K in K_VALUES:
    ps, rs = [], []
    for i in range(sample_size):
        q_label           = query_labels[i]
        retrieved_labels  = pseudo_labels[indices[i, 1:K+1]]          # skip self
        relevant_ret      = (retrieved_labels == q_label).sum()
        total_relevant    = max(1, (pseudo_labels == q_label).sum() - 1)

        ps.append(relevant_ret / K)
        rs.append(relevant_ret / min(K, total_relevant))

    avg_p  = np.mean(ps) * 100
    avg_r  = np.mean(rs) * 100
    avg_f1 = 2 * avg_p * avg_r / (avg_p + avg_r + 1e-9)
    precision_at_k.append(avg_p)
    recall_at_k.append(avg_r)
    f1_at_k.append(avg_f1)

# ── MAP@10 ─────────────────────────────────────────────────────────────────────
K_map    = 10
ap_list  = []
for i in range(sample_size):
    q_label          = query_labels[i]
    retrieved_labels = pseudo_labels[indices[i, 1:K_map+1]]
    hits, ap         = 0, 0.0
    for rank, rl in enumerate(retrieved_labels, start=1):
        if rl == q_label:
            hits += 1
            ap   += hits / rank
    total_rel = max(1, min(K_map, (pseudo_labels == q_label).sum() - 1))
    ap_list.append(ap / total_rel)
map_at_10 = np.mean(ap_list) * 100

# ── NDCG@5 ────────────────────────────────────────────────────────────────────
K_ndcg     = 5
ndcg_list  = []
for i in range(sample_size):
    q_label          = query_labels[i]
    retrieved_labels = pseudo_labels[indices[i, 1:K_ndcg+1]]
    relevance        = (retrieved_labels == q_label).astype(float)
    dcg   = sum(r / np.log2(rank + 1) for rank, r in enumerate(relevance, start=1))
    idcg  = sum(r / np.log2(rank + 1) for rank, r in enumerate(sorted(relevance, reverse=True), start=1))
    ndcg_list.append(dcg / idcg if idcg > 0 else 0.0)
ndcg_at_5 = np.mean(ndcg_list) * 100

# ── Embedding stats ────────────────────────────────────────────────────────────
norms          = np.linalg.norm(feature_list, axis=1)
avg_nn_dist    = distances[:, 1].mean()   # avg distance to nearest neighbor (excl. self)

# ══════════════════════════════════════════════════════════════════════════════
# PRINT RESULTS
# ══════════════════════════════════════════════════════════════════════════════
print("┌──────────────────────────────────────────────────────────────┐")
print("│                   RETRIEVAL METRICS                         │")
print("├──────────────────────────────────────────────────────────────┤")
print(f"│  Self-Retrieval Accuracy   :  {self_retrieval_acc:6.2f}%                    │")
print("├──────────────────────────────────────────────────────────────┤")
print(f"│  {'Metric':<24} {'K=1':>7} {'K=3':>7} {'K=5':>7} {'K=10':>7}    │")
print("├──────────────────────────────────────────────────────────────┤")
print(f"│  {'Precision@K':<24} " + " ".join(f"{v:>7.2f}%" for v in precision_at_k) + "    │")
print(f"│  {'Recall@K':<24} " + " ".join(f"{v:>7.2f}%" for v in recall_at_k)    + "    │")
print(f"│  {'F1-Score@K':<24} " + " ".join(f"{v:>7.2f}%" for v in f1_at_k)      + "    │")
print("├──────────────────────────────────────────────────────────────┤")
print(f"│  MAP@10  (Mean Avg Precision)  :  {map_at_10:6.2f}%                    │")
print(f"│  NDCG@5                        :  {ndcg_at_5:6.2f}%                    │")
print("├──────────────────────────────────────────────────────────────┤")
print("│                   EMBEDDING QUALITY                         │")
print("├──────────────────────────────────────────────────────────────┤")
print(f"│  Feature dimension              :  {feature_list.shape[1]}                      │")
print(f"│  Total items indexed            :  {len(feature_list):,}                   │")
print(f"│  Avg L2-norm                    :  {norms.mean():.4f}                   │")
print(f"│  Norm std-dev                   :  {norms.std():.4f}                   │")
print(f"│  Avg dist to nearest neighbor   :  {avg_nn_dist:.4f}                   │")
print("├──────────────────────────────────────────────────────────────┤")
print("│                   MODEL INFO                                 │")
print("├──────────────────────────────────────────────────────────────┤")
print("│  Backbone      : ResNet50 (ImageNet pre-trained)            │")
print("│  Feature layer : GlobalMaxPooling2D  (2048-dim)             │")
print("│  Retrieval     : KNN — Euclidean distance, brute-force      │")
print(f"│  Pseudo-labels : KMeans  ({N_CLUSTERS} clusters)                        │")
print(f"│  Eval sample   : {sample_size:,} queries                           │")
print("└──────────────────────────────────────────────────────────────┘")
print()
