import pickle
import math
from collections import Counter
import networkx as nx
from difflib import get_close_matches

def load_graph(path="kg.gpickle"):
    with open(path, "rb") as f:
        return pickle.load(f)

def find_song_node(G, song_name, artist_name=None):
    if artist_name:
        candidate = f"{song_name} - {artist_name}"
        if candidate in G:
            return candidate

    song_name_lower = song_name.lower()
    artist_lower    = artist_name.lower() if artist_name else None
    song_nodes = [n for n in G.nodes if isinstance(n, str) and G.nodes[n].get("type") == "song"]

    # If an artist hint is given, only match nodes that contain the artist name.
    # This prevents "God Plan Drake" matching "Gods Man - Aimee Mann (Parody)".
    if artist_lower:
        song_nodes = [n for n in song_nodes if artist_lower in n.lower()]

    # 1. Exact prefix match
    for node in song_nodes:
        if node.lower().startswith(song_name_lower):
            return node

    # 2. Substring match
    for node in song_nodes:
        if song_name_lower in node.lower():
            return node

    # 3. Fuzzy match — pre-filter to nodes sharing the first word, then difflib
    words = song_name_lower.split()
    if words:
        candidates = [n for n in song_nodes if words[0] in n.lower()]
        if candidates:
            lower_to_orig = {n.lower(): n for n in candidates}
            matches = get_close_matches(song_name_lower, lower_to_orig.keys(), n=1, cutoff=0.6)
            if matches:
                return lower_to_orig[matches[0]]

    return None

def find_artist_node(G, artist_name):
    artist_lower = artist_name.lower()
    for node in G.nodes:
        if isinstance(node, str) and G.nodes[node].get("type") == "artist":
            if node.lower() == artist_lower:
                return node
    for node in G.nodes:
        if isinstance(node, str) and G.nodes[node].get("type") == "artist":
            if artist_lower in node.lower():
                return node
    return None

def _node_data(G, node):
    """Safe G.nodes lookup — returns {} for NaN / non-string nodes that exist
    in older graphs built before the NaN-guard was added to knowledge_graph.py."""
    if not isinstance(node, str):
        return {}
    return G.nodes.get(node, {})

def _get_song_artist(G, song_id):
    for neighbor, edge_data in G[song_id].items():
        if _node_data(G, neighbor).get("type") == "artist" and edge_data.get("relation") == "BY_ARTIST":
            return neighbor
    return None

def _get_song_genre(G, song_id):
    """Return the first genre node name for song_id, or None."""
    if song_id not in G:
        return None
    for neighbor, edge_data in G[song_id].items():
        if _node_data(G, neighbor).get("type") == "genre" and edge_data.get("relation") == "HAS_GENRE":
            return neighbor
    return None

def _get_song_genres(G, song_id):
    """Return ALL genre node names for song_id as a set."""
    if song_id not in G:
        return set()
    return {nb for nb, ed in G[song_id].items()
            if _node_data(G, nb).get("type") == "genre" and ed.get("relation") == "HAS_GENRE"}

def _get_song_sentiment(G, song_id):
    """Return the sentiment/emotion node name for song_id, or None."""
    if song_id not in G:
        return None
    for neighbor, edge_data in G[song_id].items():
        if _node_data(G, neighbor).get("type") == "sentiment" and edge_data.get("relation") == "HAS_SENTIMENT":
            return neighbor
    return None

def _diversify(songs, G, max_per_artist=1, target=None):
    """Cap results to max_per_artist songs per artist to avoid same-artist clusters.
    If target is given and the first pass yields fewer results, retries with a
    progressively looser limit so we always try to return target songs."""
    def _pass(limit):
        seen, result = {}, []
        for song in songs:
            artist = _get_song_artist(G, song) if song in G else None
            if seen.get(artist, 0) < limit:
                result.append(song)
                seen[artist] = seen.get(artist, 0) + 1
        return result

    result = _pass(max_per_artist)
    if target:
        limit = max_per_artist + 1
        while len(result) < target and limit <= 5:
            result = _pass(limit)
            limit += 1
    return result

def _score_from_node(G, song_id, sentiment_node=None):
    """Full KG scoring from a seed song: FEATURE_SIMILAR (+ two-hop),
    genre/sentiment two-hop boost with combo bonus, BPM tiebreaker, and
    popularity normalisation.
    SIMILAR_TO edges are excluded — they come from Spotify's pre-built dataset
    columns and are biased toward popular songs, causing top-of-database drift."""
    scores = {}

    # --- LYRIC_SIMILAR edges (lyrical content signal, ×0.8) ---
    # Complements FEATURE_SIMILAR with what songs talk about rather than how they sound.
    # Weighted below FEATURE_SIMILAR to keep audio similarity the dominant signal.
    for neighbor, edge_data in G[song_id].items():
        if _node_data(G, neighbor).get("type") != "song":
            continue
        if edge_data.get("relation") == "LYRIC_SIMILAR":
            weight = edge_data.get("weight", 0)
            scores[neighbor] = scores.get(neighbor, 0) + weight * 0.8

    # --- Direct FEATURE_SIMILAR edges (primary audio signal) ---
    # Weight ×4.0 so genuine kNN audio neighbours clearly outrank songs that
    # merely share a genre tag. Without this the genre boost (+0.5 per genre)
    # dominates, causing unrelated artists with wrong genre tags to score equally.
    feature_similar_neighbors = []
    for neighbor, edge_data in G[song_id].items():
        if _node_data(G, neighbor).get("type") != "song":
            continue
        if edge_data.get("relation") == "FEATURE_SIMILAR":
            weight = edge_data.get("weight", 0)
            scores[neighbor] = scores.get(neighbor, 0) + weight * 4.0
            feature_similar_neighbors.append(neighbor)

    # --- Two-hop FEATURE_SIMILAR (A → B → C, discounted to ×2.0) ---
    # Keeps the same 50% discount relative to the direct weight (4.0 → 2.0).
    for hop1 in feature_similar_neighbors:
        for hop2, edge_data2 in G[hop1].items():
            if hop2 == song_id:
                continue
            if _node_data(G, hop2).get("type") != "song":
                continue
            if edge_data2.get("relation") == "FEATURE_SIMILAR":
                weight2 = edge_data2.get("weight", 0)
                scores[hop2] = scores.get(hop2, 0) + weight2 * 2.0

    # --- Genre and sentiment two-hop boosts ---
    # Track each set separately so we can reward songs matching BOTH.
    genre_scored     = set()
    sentiment_scored = set()

    for neighbor, edge_data in G[song_id].items():
        node_type = _node_data(G, neighbor).get("type")
        relation  = edge_data.get("relation")

        if node_type == "sentiment" and relation == "HAS_SENTIMENT":
            # Ablation: removing sentiment → -59% precision (2nd most important).
            # Weighted by emotion_confidence so songs most strongly about the target
            # emotion (P ≈ 0.9) outrank borderline ones (P ≈ 0.5).
            target_sentiment = sentiment_node if sentiment_node is not None else neighbor
            if neighbor != target_sentiment:
                continue
            for song_neighbor, _ in G[neighbor].items():
                if song_neighbor == song_id:
                    continue
                if _node_data(G, song_neighbor).get("type") == "song":
                    conf = _node_data(G, song_neighbor).get("emotion_confidence", 1.0)
                    scores[song_neighbor] = scores.get(song_neighbor, 0) + 2.5 * conf
                    sentiment_scored.add(song_neighbor)

        elif node_type == "genre" and relation == "HAS_GENRE":
            # Genre is a recall signal (finds the right cluster) but the ablation
            # shows it contributes nothing to ranking quality (0.00% NDCG delta).
            # Reduced from +1.0 to +0.5 per genre match so that feature similarity
            # and sentiment do more of the fine-grained ranking work.
            for song_neighbor, _ in G[neighbor].items():
                if song_neighbor == song_id:
                    continue
                if _node_data(G, song_neighbor).get("type") == "song":
                    scores[song_neighbor] = scores.get(song_neighbor, 0) + 0.5
                    genre_scored.add(song_neighbor)

    # --- Combo bonus: songs matching BOTH genre AND sentiment rank higher ---
    # Reduced from +2.5 to +1.5 × conf so FEATURE_SIMILAR (×4.0) remains
    # clearly dominant over the genre+sentiment cluster signal.
    for song in genre_scored & sentiment_scored:
        conf = _node_data(G, song).get("emotion_confidence", 1.0)
        scores[song] = scores.get(song, 0) + 1.5 * conf

    # --- BPM tiebreaker ---
    query_tempo = G.nodes[song_id].get("tempo")
    if query_tempo is not None:
        for candidate in list(scores):
            cand_tempo = G.nodes[candidate].get("tempo")
            if cand_tempo is not None:
                proximity = max(0.0, 1.0 - abs(query_tempo - cand_tempo) * 3)
                scores[candidate] = scores.get(candidate, 0) + proximity * 0.1

    # --- Popularity normalisation ---
    # Dampen bias toward structurally well-connected (popular) songs by
    # dividing by the log of the node's degree in the graph.
    for song in list(scores):
        deg = G.degree(song)
        if deg > 1:
            scores[song] /= math.log1p(deg)

    return scores

# ---------------------------------------------------------------------------
# Public recommendation functions
# ---------------------------------------------------------------------------

def get_recommendations(G, song_name, artist_name=None, top_n=5, sentiment_node=None, offset=0):
    # If song_name is already an exact node ID in the graph, use it directly
    if song_name in G and _node_data(G, song_name).get("type") == "song":
        song_id = song_name
    else:
        song_id = find_song_node(G, song_name, artist_name)
    if song_id is None:
        return []
    scores = _score_from_node(G, song_id, sentiment_node=sentiment_node)
    scores.pop(song_id, None)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    pool   = _diversify([s for s, _ in ranked[:top_n * 12]], G, max_per_artist=2, target=top_n)
    if not pool:
        return []
    page  = offset % max(1, len(pool) // top_n)
    start = page * top_n
    return pool[start:start + top_n]


def get_recommendations_by_artist(G, artist_name, sentiment_node=None, top_n=5, offset=0):
    artist_id = find_artist_node(G, artist_name)
    if artist_id is None:
        return []

    artist_songs = [n for n in G.neighbors(artist_id) if _node_data(G, n).get("type") == "song"]
    if not artist_songs:
        return []

    # --- Centroid-based seed selection ---
    # Uses all 9 stored features with timbral features (speechiness, liveness,
    # acousticness, instrumentalness) weighted ×2.0 to match the kNN weighting
    # used when building FEATURE_SIMILAR edges.
    feature_keys    = ["tempo", "energy", "danceability", "positiveness",
                        "speechiness", "liveness", "acousticness", "instrumentalness"]
    feature_weights = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]

    def get_features(song):
        d = G.nodes.get(song, {})
        raw = [float(d.get(k) or 0.5) for k in feature_keys]
        return [v * w for v, w in zip(raw, feature_weights)]

    all_feats  = [get_features(s) for s in artist_songs]
    centroid   = [sum(col) / len(col) for col in zip(*all_feats)]

    def dist_to_centroid(song):
        vec = get_features(song)
        return sum((a - b) ** 2 for a, b in zip(vec, centroid))

    # Build a candidate pool of the 15 most centroid-representative songs,
    # then randomly sample K_SEEDS from that pool using offset as the random seed.
    # This ensures each shuffle call explores a genuinely different slice of
    # the artist's catalogue rather than always using the same 5 songs.
    import random as _random
    K_SEEDS      = min(5, len(artist_songs))
    POOL_SIZE    = min(15, len(artist_songs))
    seed_pool    = sorted(artist_songs, key=dist_to_centroid)[:POOL_SIZE]
    rng          = _random.Random(offset)
    seeds        = rng.sample(seed_pool, K_SEEDS)

    # --- Multi-seed score aggregation ---
    aggregated = {}
    for seed in seeds:
        for song, score in _score_from_node(G, seed, sentiment_node=sentiment_node).items():
            aggregated[song] = aggregated.get(song, 0) + score

    for s in artist_songs:
        aggregated.pop(s, None)

    ranked = sorted(aggregated.items(), key=lambda x: x[1], reverse=True)
    pool   = _diversify([s for s, _ in ranked[:top_n * 12]], G, max_per_artist=2, target=top_n)
    if not pool:
        return []
    page  = offset % max(1, len(pool) // top_n)
    start = page * top_n
    return pool[start:start + top_n]


# Normalise noisy/duplicate sentiment labels that appear in the dataset
_SENTIMENT_NORM = {
    "Love":      "love",    # duplicate capitalisation
    "angry":     "anger",   # synonym
    "True":      "joy",     # data error — positive sentiment
    "pink":      "joy",     # data error — positive sentiment
    "thirst":    "joy",     # data error — map to nearest basic emotion
    "interest":  "joy",     # positive arousal
    "confusion": "surprise" # closest basic emotion
}

def get_recommendations_by_sentiment(G, sentiment_node, top_n=5, genre_filter=None, offset=0):
    sentiment_node = _SENTIMENT_NORM.get(str(sentiment_node), str(sentiment_node))
    if sentiment_node not in G:
        return []

    # Score every song connected to this sentiment node.
    # Combines two signals:
    #   - FEATURE_SIMILAR connectivity: songs well-connected within the emotion cluster
    #   - SIMILAR_TO connection count: songs widely cited as similar by other artists
    #     (a proxy for mainstream/quality). Tightly-clustered obscure artists (e.g.
    #     regional clusters) have few SIMILAR_TO connections and score lower as seeds.
    seed_scores = {}
    for song_id, _ in G[sentiment_node].items():
        if _node_data(G, song_id).get("type") != "song":
            continue

        feat_weights, sim_to_count = [], 0
        for neighbor, edge_data in G[song_id].items():
            if _node_data(G, neighbor).get("type") != "song":
                continue
            relation = edge_data.get("relation")
            if relation == "FEATURE_SIMILAR":
                feat_weights.append(edge_data.get("weight", 0))
            elif relation == "SIMILAR_TO" and edge_data.get("source") != song_id:
                # Reverse edge only: other songs cited this as similar.
                # High reverse count = widely-referenced = better seed.
                sim_to_count += 1

        # Cap FEATURE_SIMILAR to the top K=5 weights so dense local clusters
        # (e.g. one artist with 200 songs all pointing to each other) don't
        # accumulate hundreds of reverse-edge points and dominate seed selection.
        feat_score = sum(sorted(feat_weights, reverse=True)[:5])
        score = 1.0 + feat_score + sim_to_count * 1.0
        seed_scores[song_id] = score

    if not seed_scores:
        return []

    # --- Multi-seed aggregation ---
    # Diversify seeds across artists (max 1 per artist) so one prolific artist
    # doesn't dominate all 5 seeds and monopolise the final recommendations.
    K_SEEDS      = 5
    ranked_seeds = sorted(seed_scores.items(), key=lambda x: x[1], reverse=True)
    top_seeds    = _diversify([s for s, _ in ranked_seeds[:K_SEEDS * 10]], G,
                              max_per_artist=1, target=K_SEEDS)

    aggregated = {}
    for seed in top_seeds:
        for song, score in _score_from_node(G, seed, sentiment_node=sentiment_node).items():
            aggregated[song] = aggregated.get(song, 0) + score

    for seed in top_seeds:
        aggregated.pop(seed, None)

    # --- Optional genre filter ---
    if genre_filter:
        aggregated = {s: sc for s, sc in aggregated.items()
                      if genre_filter in _get_song_genres(G, s)}

    ranked = sorted(aggregated.items(), key=lambda x: x[1], reverse=True)
    pool   = _diversify([s for s, _ in ranked[:top_n * 12]], G, max_per_artist=2, target=top_n)
    if not pool:
        return []
    page  = offset % max(1, len(pool) // top_n)
    start = page * top_n
    return pool[start:start + top_n]


def get_similar_artists(G, artist_name, top_n=5):
    """Find artists whose songs are most audio-similar to the query artist's songs.

    For every song by the query artist, counts how many times each other artist
    appears in the FEATURE_SIMILAR neighbourhood. Artists with high counts
    consistently share audio characteristics with the query artist across
    their whole catalogue — not just in the current recommendation set.
    """
    artist_id = find_artist_node(G, artist_name)
    if not artist_id:
        return []

    artist_songs = [n for n in G.neighbors(artist_id)
                    if _node_data(G, n).get("type") == "song"]
    if not artist_songs:
        return []

    counts = Counter()
    for song in artist_songs:
        for neighbor, edge_data in G[song].items():
            if edge_data.get("relation") != "FEATURE_SIMILAR":
                continue
            if _node_data(G, neighbor).get("type") != "song":
                continue
            for nb in G[neighbor]:
                if _node_data(G, nb).get("type") == "artist" and nb != artist_id:
                    counts[nb] += 1

    return counts.most_common(top_n)
