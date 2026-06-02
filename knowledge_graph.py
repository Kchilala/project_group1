import pandas as pd
import networkx as nx
from sklearn.preprocessing import MinMaxScaler, normalize
from sklearn.neighbors import NearestNeighbors
import pickle

USE_MODEL = False        # if False, use existing emotion labels; if True, use model predictions
COMPUTE_CONFIDENCE = True  # run model to score how strongly each song matches its emotion
                            # requires spotify_model_final — GPU strongly recommended (CPU ≈ 2 hrs)

if USE_MODEL:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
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

# --- Emotion label normalisation ---
# Consolidates duplicate/noisy labels that appear in the dataset.
# Done at build time so the KG has clean, merged sentiment nodes.
_EMOTION_REMAP = {
    "Love":      "love",     # duplicate capitalisation
    "angry":     "anger",    # synonym — merge into single anger cluster
    "True":      "joy",      # data error
    "pink":      "joy",      # data error
    "thirst":    "joy",      # data error
    "interest":  "joy",      # positive arousal, closest to joy
    "confusion": "surprise", # closest basic emotion
}
df["sentiment"] = df["sentiment"].map(lambda x: _EMOTION_REMAP.get(str(x), str(x)))

# ----------- Emotion confidence scores via TF-IDF -----------
# For each song, compute cosine similarity between its lyrics and the centroid of all
# lyrics in its emotion cluster. Songs that use vocabulary typical of their emotion
# (e.g. "love" songs full of love-related words) score closer to 1.0; outliers score
# lower. This gives per-song emotional strength scores with no GPU required (~5 min).
if COMPUTE_CONFIDENCE:
    print("computing emotion confidence via TF-IDF lyric similarity...")
    try:
        import numpy as _np
        from sklearn.feature_extraction.text import TfidfVectorizer

        # Sparse TF-IDF matrix — memory efficient even at 551k rows
        _tfidf = TfidfVectorizer(max_features=15000, min_df=5,
                                 stop_words="english", sublinear_tf=True)
        _X      = _tfidf.fit_transform(df["text"].astype(str))
        _X_norm = normalize(_X, norm="l2")   # L2-normalise rows (in sparse form)

        # Per-emotion centroid = mean of all L2-normed row vectors for that emotion.
        # Raw cosine similarities are low (~0.05–0.35) because individual songs only
        # overlap with a fraction of the centroid's vocabulary.  We convert each score
        # to a percentile rank within its emotion class so the stored value means
        # "this song is in the top X% of <emotion> songs by lyrical match" — more
        # interpretable both in hover text and for relative scoring.
        from scipy.stats import rankdata as _rankdata
        _sents = df["sentiment"].astype(str).values
        _confs = _np.ones(len(df))
        for _emo in _np.unique(_sents):
            _mask     = _sents == _emo
            _centroid = normalize(_np.asarray(_X_norm[_mask].mean(axis=0)), norm="l2")
            _sims     = _np.asarray(_X_norm[_mask].dot(_centroid.T)).flatten()
            # Convert to 0–1 percentile rank within this emotion class
            _confs[_mask] = _rankdata(_sims) / _mask.sum()

        df["emotion_confidence"] = _confs
        print(f"  done — median percentile = {df['emotion_confidence'].median():.3f}")

    except Exception as _exc:
        print(f"  confidence computation failed: {_exc} — using 1.0 fallback")
        df["emotion_confidence"] = 1.0
else:
    df["emotion_confidence"] = 1.0

# Normalise Tempo to [0, 1] for node storage (used in BPM proximity scoring)
scaler = MinMaxScaler()
df["Tempo_norm"] = scaler.fit_transform(df[["Tempo"]])

# Parse Loudness — stored as strings like "-6.85db"
df["Loudness"] = pd.to_numeric(
    df["Loudness (db)"].astype(str).str.replace("db", "", regex=False),
    errors="coerce"
).fillna(0.0)

# Normalise all 9 audio features to [0, 1] for within-group similarity.
# Positiveness is now included — within a (Genre × Sentiment) group every song
# already shares the same emotion label, so Positiveness gives useful fine-grained
# separation rather than just duplicating the sentiment signal.
AUDIO_FEAT_COLS = [
    "Energy", "Danceability", "Speechiness", "Liveness",
    "Acousticness", "Instrumentalness", "Positiveness", "Tempo", "Loudness"
]
AUDIO_NORM_COLS = [f"{c}_norm" for c in AUDIO_FEAT_COLS]
audio_scaler = MinMaxScaler()
df[AUDIO_NORM_COLS] = audio_scaler.fit_transform(df[AUDIO_FEAT_COLS])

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
        positiveness=row["Positiveness"],
        speechiness=row["Speechiness"],
        liveness=row["Liveness"],
        acousticness=row["Acousticness"],
        instrumentalness=row["Instrumentalness"],
        loudness=row["Loudness"],
        emotion_confidence=row["emotion_confidence"],
    )

    artist = row["Artist(s)"]
    if pd.notna(artist):
        G.add_node(artist, type="artist")
        G.add_edge(song_id, artist, relation="BY_ARTIST")

    genre = row["Genre"]
    if pd.notna(genre):
        for _g in str(genre).split(","):
            _g = _g.strip().replace("-", " ")  # normalise: hip-hop → hip hop
            if _g:
                G.add_node(_g, type="genre")
                G.add_edge(song_id, _g, relation="HAS_GENRE")

    sentiment = row["sentiment"]
    if pd.notna(sentiment):
        G.add_node(str(sentiment), type="sentiment")
        G.add_edge(song_id, str(sentiment), relation="HAS_SENTIMENT")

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
                weight=float(score),
                source=song_id   # track direction: song_id listed sim_id as similar
            )

# --- FEATURE_SIMILAR edges via within-group k-NN ---
# Group by (Genre, sentiment) so every FEATURE_SIMILAR edge connects songs sharing
# the same genre tag and emotion. Within each group, k-NN on weighted audio features.
# Ablation shows timbral features (Speechiness, Acousticness, Liveness, Instrumentalness)
# better predict perceived similarity than rhythmic features (Energy, Danceability, Tempo).
# Timbral features are up-weighted 2× before L2-normalisation so they have more
# influence on which songs are considered nearest neighbours.
import numpy as _np
_FEAT_WEIGHTS = _np.array([
    1.0,  # Energy
    1.0,  # Danceability
    2.0,  # Speechiness   ← timbral
    2.0,  # Liveness       ← timbral
    2.0,  # Acousticness   ← timbral
    2.0,  # Instrumentalness ← timbral
    1.0,  # Positiveness
    1.0,  # Tempo
    1.0,  # Loudness
])

K = 5
print("computing within-group FEATURE_SIMILAR edges (Genre × Sentiment, timbral-weighted)...")

total_edges = 0
for (genre, sentiment), group in df.groupby(["Genre", "sentiment"]):
    if len(group) < 2:
        continue

    feats = group[AUDIO_NORM_COLS].to_numpy() * _FEAT_WEIGHTS
    unit_feats = normalize(feats, norm="l2")

    k = min(K + 1, len(group))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="kd_tree")
    nn.fit(unit_feats)
    distances, indices = nn.kneighbors(unit_feats)

    group_song_ids = (group["song"] + " - " + group["Artist(s)"]).values

    for i, (dists, idxs) in enumerate(zip(distances, indices)):
        s1 = group_song_ids[i]
        for dist, j in zip(dists[1:], idxs[1:]):   # skip self (index 0)
            s2 = group_song_ids[j]
            # For L2-normalised vectors: cos_sim = 1 - euclidean_dist² / 2
            similarity = float(1.0 - (dist ** 2) / 2.0)
            G.add_edge(s1, s2, relation="FEATURE_SIMILAR", weight=similarity)
            total_edges += 1

print(f"added {total_edges:,} FEATURE_SIMILAR edges across {df.groupby(['Genre', 'sentiment']).ngroups} groups ({len(AUDIO_FEAT_COLS)} audio features)")

# --- LYRIC_SIMILAR edges via within-group TF-IDF kNN ---
# Complements FEATURE_SIMILAR (audio) with lyrical content similarity.
# Songs in the same genre+emotion group that talk about similar things get
# LYRIC_SIMILAR edges, helping rank emotionally on-theme songs higher.
from sklearn.feature_extraction.text import TfidfVectorizer as _TfidfVec

K_LYR         = 5    # lyric neighbours per song
MAX_LYR_GROUP = 200  # sample large groups to keep computation tractable

print("computing within-group LYRIC_SIMILAR edges (Genre × Sentiment, TF-IDF)...")
_lyr_vec  = _TfidfVec(max_features=5000, min_df=5, stop_words="english", sublinear_tf=True)
_X_lyr    = _lyr_vec.fit_transform(df["text"].astype(str))
_X_lyr_n  = normalize(_X_lyr, norm="l2")

lyric_edges = 0
for (genre, sentiment_val), group in df.groupby(["Genre", "sentiment"]):
    if len(group) < 2:
        continue
    if len(group) > MAX_LYR_GROUP:
        group = group.sample(MAX_LYR_GROUP, random_state=42)
    row_idx   = group.index.tolist()
    grp_mat   = _X_lyr_n[row_idx]
    sids      = (group["song"] + " - " + group["Artist(s)"]).values
    k_actual  = min(K_LYR + 1, len(group))
    nn_lyr    = NearestNeighbors(n_neighbors=k_actual, metric="euclidean", algorithm="brute")
    nn_lyr.fit(grp_mat)
    distances, indices = nn_lyr.kneighbors(grp_mat)
    for i, (dists, idxs) in enumerate(zip(distances, indices)):
        s1 = sids[i]
        for dist, j in zip(dists[1:], idxs[1:]):
            s2 = sids[j]
            sim = float(1.0 - (dist ** 2) / 2.0)
            G.add_edge(s1, s2, relation="LYRIC_SIMILAR", weight=sim)
            lyric_edges += 1

print(f"added {lyric_edges:,} LYRIC_SIMILAR edges")

with open("kg.gpickle", "wb") as f:
    pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)

print("graph saved as kg.gpickle")
print("nodes: ", G.number_of_nodes())
print("edges: ", G.number_of_edges())