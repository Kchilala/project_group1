import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import ndcg_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

KNOWLEDGE_GRAPH_PATH = "kg.gpickle"

print("loading graph")
with open(KNOWLEDGE_GRAPH_PATH, "rb") as f:
    G = pickle.load(f)

df = pd.read_csv("spotify_dataset.csv")

valid_nodes = set(G.nodes)

def make_song_id(row):
    return f"{row['song']} - {row['Artist(s)']}"

df["song_id"] = df.apply(make_song_id, axis=1)
df = df[df["song_id"].isin(valid_nodes)]

def recommend(graph, song, top_n=10):
    if song not in graph:
        return []

    results = []

    for neighbor, edge_data in graph[song].items():
        if edge_data.get("relation") in ["SIMILAR_TO", "FEATURE_SIMILAR"]:
            results.append((neighbor, edge_data.get("weight", 1)))

    results.sort(key=lambda x: x[1], reverse=True)
    return [r[0] for r in results[:top_n]]

def get_truth(row):
    gt = []

    sim_songs = [
        (row["Similar Song 1"], row["Similar Artist 1"]),
        (row["Similar Song 2"], row["Similar Artist 2"]),
        (row["Similar Song 3"], row["Similar Artist 3"]),
    ]

    for song, artist in sim_songs:
        if pd.notna(song):
            gt.append(f"{song} - {artist}")

    return gt

def evaluate_precision_recall(df, graph, sample_size=200):
    df_sample = df.sample(sample_size, random_state=0)

    precisions = []
    recalls = []

    for i, (_, row) in enumerate(df_sample.iterrows()):
        song_id = row["song_id"]
        gt = set(get_truth(row))

        if len(gt) == 0:
            continue

        preds = set(recommend(graph, song_id, top_n=10))

        if len(preds) == 0:
            continue

        tp = len(preds & gt)

        precision = tp / len(preds)
        recall = tp / len(gt)

        precisions.append(precision)
        recalls.append(recall)

    return np.mean(precisions), np.mean(recalls)

def evaluate_ndcg(df, graph, sample_size=100):
    df_sample = df.sample(sample_size, random_state=0)

    ndcg_scores = []

    for i, (_, row) in enumerate(df_sample.iterrows()):
        song_id = row["song_id"]
        gt = set(get_truth(row))

        preds = recommend(graph, song_id, top_n=10)

        if len(preds) == 0:
            continue

        y_true = [1 if p in gt else 0 for p in preds]
        y_score = list(range(len(preds), 0, -1))

        ndcg = ndcg_score([y_true], [y_score])
        ndcg_scores.append(ndcg)

    return np.mean(ndcg_scores)

def evaluate_silhouette(df):
    df_sample = df.sample(2000, random_state=0)

    features = df_sample[[
        "Tempo", "Energy", "Danceability", "Positiveness"
    ]].values

    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=10, random_state=0, n_init=10)
    labels = kmeans.fit_predict(X)

    score = silhouette_score(X, labels)
    return score

precision, recall = evaluate_precision_recall(df, G, sample_size=200)
ndcg = evaluate_ndcg(df, G, sample_size=100)
silhouette = evaluate_silhouette(df)

print(f"precision:  {precision:.4f}")
print(f"recall:     {recall:.4f}")
print(f"NDCG:       {ndcg:.4f}")
print(f"silhouette: {silhouette:.4f}")