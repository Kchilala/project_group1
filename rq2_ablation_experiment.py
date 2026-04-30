

import time
import pandas as pd
import numpy as np
import networkx as nx
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import ndcg_score as sklearn_ndcg

SAMPLE_SIZE       = 500    # number of query songs used for evaluation
TOP_N             = 5      # recommendations per query
BPM_THRESHOLD     = 15     # ±BPM window for "similar tempo" in ground truth
FEATURE_SUBSET    = 1000   # songs sampled to build FEATURE_SIMILAR edges
FEATURE_THRESHOLD = 0.5    # max summed distance across features for FEATURE_SIMILAR
DATASET_SAMPLE    = 20_000 # subsample rows from the CSV (None = use all 550K rows)
RANDOM_STATE      = 42
DATA_PATH         = "spotify_dataset.csv"

NEEDED_COLS = [
    "Artist(s)", "song", "emotion", "Genre", "Tempo", "Energy", "Danceability",
    "Similar Artist 1", "Similar Song 1", "Similarity Score 1",
    "Similar Artist 2", "Similar Song 2", "Similarity Score 2",
    "Similar Artist 3", "Similar Song 3", "Similarity Score 3",
]

def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, usecols=NEEDED_COLS, low_memory=False)
    if DATASET_SAMPLE and len(df) > DATASET_SAMPLE:
        df = df.sample(DATASET_SAMPLE, random_state=RANDOM_STATE).reset_index(drop=True)
    df["song_id"]    = df.apply(lambda r: f"{r['song']} - {r['Artist(s)']}", axis=1)
    df["sentiment"]  = df["emotion"]               # use existing labels (no model)
    scaler           = MinMaxScaler()
    df["Tempo_norm"] = scaler.fit_transform(df[["Tempo"]])
    return df

def precompute_feature_pairs(df: pd.DataFrame) -> list[tuple]:
    """
    Vectorised pairwise feature distances for a random subset of songs.
    Returns a list of (song_id_a, song_id_b, tempo_dist, energy_dist, dance_dist).
    """
    subset = df.sample(FEATURE_SUBSET, random_state=RANDOM_STATE).reset_index(drop=True)
    ids    = subset["song_id"].values
    feats  = subset[["Tempo_norm", "Energy", "Danceability"]].to_numpy(dtype=float)

    ii, jj   = np.triu_indices(len(subset), k=1)
    tempo_d  = np.abs(feats[ii, 0] - feats[jj, 0])
    energy_d = np.abs(feats[ii, 1] - feats[jj, 1])
    dance_d  = np.abs(feats[ii, 2] - feats[jj, 2])

    return list(zip(ids[ii], ids[jj], tempo_d, energy_d, dance_d))

def build_graph(
    df: pd.DataFrame,
    *,
    include_sentiment: bool,
    include_genre: bool,
    include_bpm: bool,
    feature_pairs: list[tuple],
) -> nx.Graph:
    G = nx.Graph()

    for _, row in df.iterrows():
        sid = row["song_id"]
        tempo_norm = float(row["Tempo_norm"]) if include_bpm else None
        G.add_node(sid, type="song", tempo_norm=tempo_norm)

        artist = str(row["Artist(s)"])
        G.add_node(artist, type="artist")
        G.add_edge(sid, artist, relation="BY_ARTIST")

        if include_genre:
            genre = str(row["Genre"])
            G.add_node(genre, type="genre")
            G.add_edge(sid, genre, relation="HAS_GENRE")

        if include_sentiment:
            sent = str(row["sentiment"])
            G.add_node(sent, type="sentiment")
            G.add_edge(sid, sent, relation="HAS_SENTIMENT")

    for _, row in df.iterrows():
        sid = row["song_id"]
        for i in range(1, 4):
            sim_song   = row.get(f"Similar Song {i}")
            sim_artist = row.get(f"Similar Artist {i}")
            sim_score  = row.get(f"Similarity Score {i}")
            if pd.notna(sim_song) and pd.notna(sim_artist):
                G.add_edge(
                    sid,
                    f"{sim_song} - {sim_artist}",
                    relation="SIMILAR_TO",
                    weight=float(sim_score),
                )

    if include_bpm:
        threshold = FEATURE_THRESHOLD            
    else:
        threshold = FEATURE_THRESHOLD * (2 / 3) 

    for s1, s2, tempo_d, energy_d, dance_d in feature_pairs:
        dist = (tempo_d + energy_d + dance_d) if include_bpm else (energy_d + dance_d)
        if dist < threshold:
            G.add_edge(s1, s2, relation="FEATURE_SIMILAR", weight=1.0 - dist / threshold)

    return G

def recommend(
    G: nx.Graph,
    song_id: str,
    top_n: int = TOP_N,
    similar_to_w: float = 1.0,
    feature_similar_w: float = 0.5,
    sentiment_w: float = 0.5,
    genre_w: float = 1.0,
    bpm_w: float = 0.4,
) -> list[str]:

    if song_id not in G:
        return []

    scores: dict[str, float] = {}

    for neighbor, edge_data in G[song_id].items():
        node_type = G.nodes[neighbor].get("type")
        relation  = edge_data.get("relation")
        weight    = float(edge_data.get("weight", 1.0))

        if node_type == "song":
            if relation == "SIMILAR_TO":
                scores[neighbor] = scores.get(neighbor, 0.0) + weight * similar_to_w
            elif relation == "FEATURE_SIMILAR":
                scores[neighbor] = scores.get(neighbor, 0.0) + weight * feature_similar_w

        elif node_type == "sentiment":
            for sn in G[neighbor]:
                if sn != song_id and G.nodes[sn].get("type") == "song":
                    scores[sn] = scores.get(sn, 0.0) + sentiment_w

        elif node_type == "genre":
            for sn in G[neighbor]:
                if sn != song_id and G.nodes[sn].get("type") == "song":
                    scores[sn] = scores.get(sn, 0.0) + genre_w

    query_tempo = G.nodes[song_id].get("tempo_norm")
    if query_tempo is not None and bpm_w > 0:
        for candidate in list(scores):
            cand_tempo = G.nodes[candidate].get("tempo_norm")
            if cand_tempo is not None:
                proximity = max(0.0, 1.0 - abs(query_tempo - cand_tempo) * 3)
                scores[candidate] = scores.get(candidate, 0.0) + proximity * bpm_w

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [s for s, _ in ranked[:top_n]]


def build_ground_truth(df: pd.DataFrame) -> dict[str, dict[str, int]]:

    gt: dict[str, dict[str, int]] = {sid: {} for sid in df["song_id"]}

    for _, group in df.groupby(["Genre", "emotion"], sort=False):
        if len(group) < 2:
            continue
        sids   = group["song_id"].to_numpy()
        tempos = group["Tempo"].to_numpy(dtype=float)

        for i in range(len(sids)):
            for j in range(len(sids)):
                if i == j:
                    continue
                score = 2 if abs(tempos[i] - tempos[j]) <= BPM_THRESHOLD else 1
                existing = gt[sids[i]].get(sids[j], 0)
                if score > existing:
                    gt[sids[i]][sids[j]] = score

    return gt


def precision_at_k(preds: list[str], relevant: dict[str, int], k: int = TOP_N) -> float:
    preds = preds[:k]
    if not preds:
        return 0.0
    return sum(1 for p in preds if relevant.get(p, 0) > 0) / k


def ndcg_at_k(preds: list[str], relevant: dict[str, int], k: int = TOP_N) -> float:
    preds = preds[:k]
    if not preds:
        return 0.0
    y_true  = [relevant.get(p, 0) for p in preds]
    y_score = list(range(len(preds), 0, -1))   # rank-descending scores
    if sum(y_true) == 0:
        return 0.0
    try:
        return float(sklearn_ndcg([y_true], [y_score]))
    except Exception:
        return 0.0

def evaluate(
    G: nx.Graph,
    test_df: pd.DataFrame,
    ground_truth: dict[str, dict[str, int]],
) -> dict:
    precisions, ndcgs = [], []
    skipped = 0

    for _, row in test_df.iterrows():
        sid      = row["song_id"]
        relevant = ground_truth.get(sid, {})

        if not relevant:          
            skipped += 1
            continue

        preds = recommend(G, sid)

        if not preds:            
            skipped += 1
            continue

        precisions.append(precision_at_k(preds, relevant))
        ndcgs.append(ndcg_at_k(preds, relevant))

    return {
        "precision@5": float(np.mean(precisions)) if precisions else 0.0,
        "ndcg@5":      float(np.mean(ndcgs))      if ndcgs      else 0.0,
        "n_evaluated": len(precisions),
        "n_skipped":   skipped,
    }


def main():

    df = load_data()
    feature_pairs = precompute_feature_pairs(df)
    ground_truth = build_ground_truth(df)
    test_df      = df.sample(SAMPLE_SIZE, random_state=RANDOM_STATE)

    variants: dict[str, dict] = {
        "Full KG":      dict(include_sentiment=True,  include_genre=True,  include_bpm=True),
        "No Sentiment": dict(include_sentiment=False, include_genre=True,  include_bpm=True),
        "No Genre":     dict(include_sentiment=True,  include_genre=False, include_bpm=True),
        "No BPM":       dict(include_sentiment=True,  include_genre=True,  include_bpm=False),
    }

    results: dict[str, dict] = {}
    for name, flags in variants.items():
        G  = build_graph(df, feature_pairs=feature_pairs, **flags)
        results[name] = evaluate(G, test_df, ground_truth)
        r = results[name]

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
    out_path = "rq2_ablation_results.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print("Experiment finished")


if __name__ == "__main__":
    main()
