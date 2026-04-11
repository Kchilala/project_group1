import torch
import pandas as pd
import networkx as nx
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.preprocessing import MinMaxScaler
import pickle

USE_MODEL = True #if false uses existing labels if true uses predicted labels 

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {device}")

print("loading dataset")
df = pd.read_csv("spotify_dataset.csv")

if USE_MODEL:
    print("using predicted labels")
    model = AutoModelForSequenceClassification.from_pretrained("spotify_model_final").to(device)
    tokenizer = AutoTokenizer.from_pretrained("spotify_model_final")
    model.eval()

    def predict_sentiment_batch(texts, batch_size=16):
        preds = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]

            inputs = tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128
            ).to(device)

            with torch.no_grad():
                outputs = model(**inputs)

            batch_preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            preds.extend(batch_preds)

            if i % 50 == 0:
                progress = ((i*batch_size) / len(texts)) * 100
                print(f"progress: {progress:.2f} %")

        return preds

    df["sentiment"] = predict_sentiment_batch(df["text"].tolist())

else:
    print("using existing labels")
    df["sentiment"] = df["emotion"]

scaler = MinMaxScaler()
df["Tempo_norm"] = scaler.fit_transform(df[["Tempo"]])

print("building knowledge graph")
G = nx.Graph()

for _, row in df.iterrows():
    song_id = f"{row['song']} - {row['Artist(s)']}"

    G.add_node(
        song_id,
        type="song",
        tempo=row["Tempo_norm"],
        energy=row["Energy"],
        danceability=row["Danceability"],
        positiveness=row["Positiveness"]
    )

    artist = row["Artist(s)"]
    G.add_node(artist, type="artist")
    G.add_edge(song_id, artist, relation="BY_ARTIST")

    genre = row["Genre"]
    G.add_node(genre, type="genre")
    G.add_edge(song_id, genre, relation="HAS_GENRE")

    sentiment = str(row["sentiment"])
    G.add_node(sentiment, type="sentiment")
    G.add_edge(song_id, sentiment, relation="HAS_SENTIMENT")

for _, row in df.iterrows():
    song_id = f"{row['song']} - {row['Artist(s)']}"

    sim_data = [
        (row["Similar Song 1"], row["Similar Artist 1"], row["Similarity Score 1"]),
        (row["Similar Song 2"], row["Similar Artist 2"], row["Similarity Score 2"]),
        (row["Similar Song 3"], row["Similar Artist 3"], row["Similarity Score 3"]),
    ]

    for song, artist, score in sim_data:
        if pd.notna(song):
            sim_id = f"{song} - {artist}"

            G.add_edge(
                song_id,
                sim_id,
                relation="SIMILAR_TO",
                weight=float(score)
            )

def feature_similarity(r1, r2):
    return (
        abs(r1["Tempo_norm"] - r2["Tempo_norm"]) +
        abs(r1["Energy"] - r2["Energy"]) +
        abs(r1["Danceability"] - r2["Danceability"])
    )

subset = df.sample(1000, random_state=42)

for i, r1 in subset.iterrows():
    for j, r2 in subset.iterrows():
        if i >= j:
            continue

        score = feature_similarity(r1, r2)

        if score < 0.5:
            s1 = f"{r1['song']} - {r1['Artist(s)']}"
            s2 = f"{r2['song']} - {r2['Artist(s)']}"

            G.add_edge(
                s1,
                s2,
                relation="FEATURE_SIMILAR",
                weight=1 - score
            )

with open("kg.gpickle", "wb") as f:
    pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)

print("graph saved as kg.gpickle")
print("nodes: ", G.number_of_nodes())
print("edges: ", G.number_of_edges())