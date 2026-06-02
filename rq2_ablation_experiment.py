
import pandas as pd
import numpy as np
import networkx as nx
from sklearn.preprocessing import MinMaxScaler, normalize
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ndcg_score as sklearn_ndcg

SAMPLE_SIZE           = 500
TOP_N                 = 5
K_NN                  = 5
DATASET_SAMPLE        = 100_000
RANDOM_STATE          = 42
DATA_PATH             = "spotify_dataset.csv"

# System uses rhythmic/mood features for audio kNN
SYS_FEAT_COLS = ["Energy", "Danceability", "Positiveness", "Tempo"]
# Ground truth uses timbral features — decoupled from system signals
GT_FEAT_COLS  = ["Speechiness", "Acousticness", "Liveness", "Instrumentalness"]

NEEDED_COLS = [
    "Artist(s)", "song", "emotion", "Genre", "Tempo", "text",
    "Energy", "Danceability", "Positiveness",
    "Speechiness", "Acousticness", "Liveness", "Instrumentalness",
]

# Emotion label normalisation — mirrors knowledge_graph.py
_EMOTION_REMAP = {
    "Love": "love", "angry": "anger", "True": "joy",
    "pink": "joy",  "thirst": "joy",  "interest": "joy", "confusion": "surprise",
}

def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, usecols=NEEDED_COLS, low_memory=False)
    if DATASET_SAMPLE and len(df) > DATASET_SAMPLE:
        df = df.sample(DATASET_SAMPLE, random_state=RANDOM_STATE).reset_index(drop=True)
    df["song_id"]    = df.apply(lambda r: f"{r['song']} - {r['Artist(s)']}", axis=1)
    df["sentiment"]  = df["emotion"].map(lambda x: _EMOTION_REMAP.get(str(x), str(x)))
    df["Tempo_norm"] = MinMaxScaler().fit_transform(df[["Tempo"]])
    return df


def compute_feature_similar_edges(df: pd.DataFrame, k: int = K_NN) -> list[tuple]:
    """Within-group kNN on normalised rhythmic audio features."""
    feat_cols = SYS_FEAT_COLS
    df = df.copy()
    df[feat_cols] = MinMaxScaler().fit_transform(df[feat_cols].to_numpy(dtype=float))
    edges = []
    for (genre, sentiment), group in df.groupby(["Genre", "sentiment"]):
        if len(group) < 2:
            continue
        feats    = normalize(group[feat_cols].to_numpy(dtype=float), norm="l2")
        k_actual = min(k + 1, len(group))
        nn       = NearestNeighbors(n_neighbors=k_actual, metric="euclidean", algorithm="kd_tree")
        nn.fit(feats)
        distances, indices = nn.kneighbors(feats)
        sids = group["song_id"].values
        for i, (dists, idxs) in enumerate(zip(distances, indices)):
            for dist, j in zip(dists[1:], idxs[1:]):
                edges.append((sids[i], sids[j], float(1.0 - (dist**2) / 2.0)))
    return edges


def compute_lyric_similar_edges(df: pd.DataFrame, k: int = K_NN,
                                max_group: int = 200) -> list[tuple]:
    """Within-group TF-IDF kNN on song lyrics — lyric content signal."""
    tfidf = TfidfVectorizer(max_features=5000, min_df=5,
                            stop_words="english", sublinear_tf=True)
    X     = tfidf.fit_transform(df["text"].astype(str))
    X_n   = normalize(X, norm="l2")
    edges = []
    for (genre, sentiment), group in df.groupby(["Genre", "sentiment"]):
        if len(group) < 2:
            continue
        if len(group) > max_group:
            group = group.sample(max_group, random_state=RANDOM_STATE)
        idx      = group.index.tolist()
        grp_mat  = X_n[idx]
        sids     = group["song_id"].values
        k_actual = min(k + 1, len(group))
        nn       = NearestNeighbors(n_neighbors=k_actual,
                                    metric="euclidean", algorithm="brute")
        nn.fit(grp_mat)
        distances, indices = nn.kneighbors(grp_mat)
        for i, (dists, idxs) in enumerate(zip(distances, indices)):
            for dist, j in zip(dists[1:], idxs[1:]):
                edges.append((sids[i], sids[j], float(1.0 - (dist**2) / 2.0)))
    return edges


def build_graph(
    df: pd.DataFrame,
    *,
    include_sentiment: bool,
    include_genre: bool,
    include_bpm: bool,
    include_feature_similar: bool,
    include_lyric_similar: bool,
    feature_edges: list[tuple],
    lyric_edges: list[tuple],
) -> nx.Graph:
    G = nx.Graph()
    for _, row in df.iterrows():
        sid = row["song_id"]
        G.add_node(sid, type="song",
                   tempo_norm=float(row["Tempo_norm"]) if include_bpm else None)
        G.add_node(str(row["Artist(s)"]), type="artist")
        G.add_edge(sid, str(row["Artist(s)"]), relation="BY_ARTIST")
        if include_genre:
            G.add_node(str(row["Genre"]), type="genre")
            G.add_edge(sid, str(row["Genre"]), relation="HAS_GENRE")
        if include_sentiment:
            G.add_node(str(row["sentiment"]), type="sentiment")
            G.add_edge(sid, str(row["sentiment"]), relation="HAS_SENTIMENT")

    if include_feature_similar:
        for s1, s2, sim in feature_edges:
            G.add_edge(s1, s2, relation="FEATURE_SIMILAR", weight=sim)
    if include_lyric_similar:
        for s1, s2, sim in lyric_edges:
            G.add_edge(s1, s2, relation="LYRIC_SIMILAR", weight=sim)
    return G


def recommend(G: nx.Graph, song_id: str, top_n: int = TOP_N) -> list[str]:
    """Scoring mirrors the actual _score_from_node:
      LYRIC_SIMILAR ×1.5, FEATURE_SIMILAR direct ×4.0, two-hop ×2.0,
      genre +0.5/match, sentiment +2.5 (flat), combo bonus +2.5, BPM ×0.1.
    """
    if song_id not in G:
        return []

    scores: dict[str, float] = {}
    feat_neighbors: list[str] = []

    for neighbor, ed in G[song_id].items():
        ntype    = G.nodes[neighbor].get("type")
        relation = ed.get("relation")
        weight   = float(ed.get("weight", 1.0))

        if ntype == "song":
            if relation == "FEATURE_SIMILAR":
                scores[neighbor] = scores.get(neighbor, 0.0) + weight * 4.0
                feat_neighbors.append(neighbor)
            elif relation == "LYRIC_SIMILAR":
                scores[neighbor] = scores.get(neighbor, 0.0) + weight * 1.5

        elif ntype == "sentiment":
            for sn in G[neighbor]:
                if sn != song_id and G.nodes[sn].get("type") == "song":
                    scores[sn] = scores.get(sn, 0.0) + 2.5

        elif ntype == "genre":
            for sn in G[neighbor]:
                if sn != song_id and G.nodes[sn].get("type") == "song":
                    scores[sn] = scores.get(sn, 0.0) + 0.5

    # Two-hop FEATURE_SIMILAR
    for hop1 in feat_neighbors:
        for hop2, ed2 in G[hop1].items():
            if hop2 != song_id and G.nodes[hop2].get("type") == "song":
                if ed2.get("relation") == "FEATURE_SIMILAR":
                    scores[hop2] = scores.get(hop2, 0.0) + ed2.get("weight", 0.0) * 2.0

    # Combo bonus — songs matching BOTH genre AND sentiment
    genre_set     = set()
    sentiment_set = set()
    for neighbor, ed in G[song_id].items():
        ntype = G.nodes[neighbor].get("type")
        if ntype == "genre":
            genre_set.update(sn for sn in G[neighbor]
                             if sn != song_id and G.nodes[sn].get("type") == "song")
        elif ntype == "sentiment":
            sentiment_set.update(sn for sn in G[neighbor]
                                 if sn != song_id and G.nodes[sn].get("type") == "song")
    for sn in genre_set & sentiment_set:
        scores[sn] = scores.get(sn, 0.0) + 2.5

    # BPM tiebreaker
    qt = G.nodes[song_id].get("tempo_norm")
    if qt is not None:
        for c in list(scores):
            ct = G.nodes[c].get("tempo_norm")
            if ct is not None:
                scores[c] = scores.get(c, 0.0) + max(0.0, 1.0 - abs(qt - ct) * 3) * 0.1

    return [s for s, _ in sorted(scores.items(), key=lambda x: -x[1])[:top_n]]


def build_ground_truth(df: pd.DataFrame):
    """Global kNN on timbral features — independent of system signals."""
    sids    = df["song_id"].values
    gt_feats = normalize(
        MinMaxScaler().fit_transform(df[GT_FEAT_COLS].to_numpy(dtype=float)),
        norm="l2"
    )
    print(f"  global kNN on GT features ({len(df):,} songs)...")
    nn = NearestNeighbors(n_neighbors=K_NN + 1, metric="euclidean", algorithm="ball_tree")
    nn.fit(gt_feats)
    _, indices = nn.kneighbors(gt_feats)
    high_sim: set[tuple] = set()
    for i, idxs in enumerate(indices):
        for j in idxs[1:]:
            high_sim.add((sids[i], sids[j]))
    return {}, high_sim, {sid: True for sid in sids}


def _relevance(query, pred, group_of, high_sim):
    return 1 if (query, pred) in high_sim else 0

def precision_at_k(preds, query, group_of, high_sim, k=TOP_N):
    preds = preds[:k]
    return sum(1 for p in preds if _relevance(query, p, group_of, high_sim) > 0) / k if preds else 0.0

def ndcg_at_k(preds, query, group_of, high_sim, k=TOP_N):
    preds = preds[:k]
    if not preds:
        return 0.0
    y_true  = [_relevance(query, p, group_of, high_sim) for p in preds]
    y_score = list(range(len(preds), 0, -1))
    if not any(y_true):
        return 0.0
    try:
        return float(sklearn_ndcg([y_true], [y_score]))
    except Exception:
        return 0.0


def evaluate(G, test_df, group_of, high_sim, has_partner):
    precisions, ndcgs, skipped = [], [], 0
    for _, row in test_df.iterrows():
        sid = row["song_id"]
        if not has_partner.get(sid, False):
            skipped += 1; continue
        preds = recommend(G, sid)
        if not preds:
            skipped += 1; continue
        precisions.append(precision_at_k(preds, sid, group_of, high_sim))
        ndcgs.append(ndcg_at_k(preds, sid, group_of, high_sim))
    return {
        "precision@5": float(np.mean(precisions)) if precisions else 0.0,
        "ndcg@5":      float(np.mean(ndcgs))      if ndcgs      else 0.0,
        "n_evaluated": len(precisions),
        "n_skipped":   skipped,
    }


def main():
    print("loading data...")
    df = load_data()

    print("computing FEATURE_SIMILAR edges...")
    feature_edges = compute_feature_similar_edges(df)
    print(f"  {len(feature_edges):,} edges")

    print("computing LYRIC_SIMILAR edges...")
    lyric_edges = compute_lyric_similar_edges(df)
    print(f"  {len(lyric_edges):,} edges")

    print("building ground truth...")
    group_of, high_sim, has_partner = build_ground_truth(df)
    test_df = df.sample(SAMPLE_SIZE, random_state=RANDOM_STATE)

    base = dict(include_bpm=True, feature_edges=feature_edges, lyric_edges=lyric_edges)
    variants = {
        "Full KG":               dict(include_sentiment=True,  include_genre=True,  include_feature_similar=True,  include_lyric_similar=True,  **base),
        "No Sentiment":          dict(include_sentiment=False, include_genre=True,  include_feature_similar=True,  include_lyric_similar=True,  **base),
        "No Genre":              dict(include_sentiment=True,  include_genre=False, include_feature_similar=True,  include_lyric_similar=True,  **base),
        "No Feature Similarity": dict(include_sentiment=True,  include_genre=True,  include_feature_similar=False, include_lyric_similar=True,  **base),
        "No Lyric Similarity":   dict(include_sentiment=True,  include_genre=True,  include_feature_similar=True,  include_lyric_similar=False, **base),
        "No Genre + No Sentiment": dict(include_sentiment=False, include_genre=False, include_feature_similar=True, include_lyric_similar=True, **base),
    }

    results = {}
    for name, flags in variants.items():
        print(f"evaluating: {name}...")
        G = build_graph(df, **flags)
        results[name] = evaluate(G, test_df, group_of, high_sim, has_partner)

    FULL = results["Full KG"]
    rows = []
    for name, r in results.items():
        rows.append({
            "variant":         name,
            "precision@5":     round(r["precision@5"], 6),
            "ndcg@5":          round(r["ndcg@5"],      6),
            "delta_precision": round(r["precision@5"] - FULL["precision@5"], 6),
            "delta_ndcg":      round(r["ndcg@5"]      - FULL["ndcg@5"],      6),
            "n_evaluated":     r["n_evaluated"],
            "n_skipped":       r["n_skipped"],
        })

    pd.DataFrame(rows).to_csv("rq2_ablation_results.csv", index=False)
    print("Experiment finished")
    for row in rows:
        print(f"  {row['variant']:28s}  prec={row['precision@5']:.4f}  ndcg={row['ndcg@5']:.4f}  d_prec={row['delta_precision']:+.4f}  d_ndcg={row['delta_ndcg']:+.4f}")


if __name__ == "__main__":
    main()
