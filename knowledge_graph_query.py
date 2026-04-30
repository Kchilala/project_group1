import pickle
import networkx as nx

def load_graph(path="kg.gpickle"):
    #load networkx graph from disk
    with open(path, "rb") as f:
        return pickle.load(f)

def find_song_node(G, song_name, artist_name=None):
    #returns the node id for a song, exact match first then partial match on song name
    if artist_name:
        candidate = f"{song_name} - {artist_name}"
        if candidate in G:
            return candidate

    #partial match on song name prefix
    song_name_lower = song_name.lower()
    for node in G.nodes:
        if isinstance(node, str) and G.nodes[node].get("type") == "song":
            if node.lower().startswith(song_name_lower):
                return node
    return None

def get_recommendations(G, song_name, artist_name=None, top_n=5, sentiment_node=None):
    #finds the input song node in the graph
    song_id = find_song_node(G, song_name, artist_name)
    if song_id is None:
        return []

    scores = {}

    #score direct neighbors via similar_to and feature_similar edges
    for neighbor, edge_data in G[song_id].items():
        if G.nodes[neighbor].get("type") != "song":
            continue
        relation = edge_data.get("relation")
        weight = edge_data.get("weight", 0)
        if relation == "SIMILAR_TO":
            scores[neighbor] = scores.get(neighbor, 0) + weight * 1.0
        elif relation == "FEATURE_SIMILAR":
            scores[neighbor] = scores.get(neighbor, 0) + weight * 0.5

    #two-hop traversal: boost songs sharing the same sentiment or genre node
    for neighbor, edge_data in G[song_id].items():
        node_type = G.nodes[neighbor].get("type")
        relation = edge_data.get("relation")

        if node_type == "sentiment" and relation == "HAS_SENTIMENT":
            #use the provided sentiment node from the lyrics prediction if available
            target_sentiment = sentiment_node if sentiment_node is not None else neighbor
            if neighbor != target_sentiment:
                continue
            for song_neighbor, _ in G[neighbor].items():
                if song_neighbor == song_id:
                    continue
                if G.nodes[song_neighbor].get("type") == "song":
                    scores[song_neighbor] = scores.get(song_neighbor, 0) + 0.5

        elif node_type == "genre" and relation == "HAS_GENRE":
            #find all songs connected to the same genre node
            for song_neighbor, _ in G[neighbor].items():
                if song_neighbor == song_id:
                    continue
                if G.nodes[song_neighbor].get("type") == "song":
                    scores[song_neighbor] = scores.get(song_neighbor, 0) + 1.0

    #bpm proximity bonus: boost candidates with tempo close to the query song
    query_tempo = G.nodes[song_id].get("tempo")
    if query_tempo is not None:
        for candidate in list(scores):
            cand_tempo = G.nodes[candidate].get("tempo")
            if cand_tempo is not None:
                proximity = max(0.0, 1.0 - abs(query_tempo - cand_tempo) * 3)
                scores[candidate] = scores.get(candidate, 0) + proximity * 0.4

    #sort by score descending and return top_n song ids
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [song for song, _ in ranked[:top_n]]

def get_recommendations_by_sentiment(G, sentiment_node, top_n=5):
    #check if sentiment node exists in the graph
    if sentiment_node not in G:
        return []

    scores = {}

    #collect all songs connected to this sentiment node
    for song_id, _ in G[sentiment_node].items():
        if G.nodes[song_id].get("type") != "song":
            continue

        #base score from being connected to the sentiment node
        scores[song_id] = scores.get(song_id, 0) + 1.0

        #boost songs that also have high similarity scores to other songs
        for neighbor, edge_data in G[song_id].items():
            if G.nodes[neighbor].get("type") != "song":
                continue
            relation = edge_data.get("relation")
            weight = edge_data.get("weight", 0)
            if relation == "SIMILAR_TO":
                scores[song_id] = scores.get(song_id, 0) + weight * 1.0
            elif relation == "FEATURE_SIMILAR":
                scores[song_id] = scores.get(song_id, 0) + weight * 0.5

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [song for song, _ in ranked[:top_n]]
