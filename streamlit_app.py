import streamlit as st
import pandas as pd
import pickle
import os
from collections import defaultdict
from transformers import pipeline
import plotly.graph_objects as go
import networkx as nx
from knowledge_graph_query import (
    load_graph,
    get_recommendations_by_sentiment,
    get_recommendations as kg_get_song_recs,
    get_recommendations_by_artist,
    get_similar_artists,
    _SENTIMENT_NORM,
)

# --- CONFIGURATION ---
st.set_page_config(page_title="Emotion Classified Music Recommendations", page_icon="🎵", layout="wide")

# --- MOCK EMOTIONS (fallback when encoders not loaded) ---
def get_mock_emotions():
    return ["Happy", "Sad", "Energetic", "Calm", "Angry"]

# --- CORE LOGIC ---

@st.cache_resource
def load_model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if os.path.exists("./spotify_model_final"):
        try:
            return pipeline("text-classification", model="./spotify_model_final", device=-1)
        except Exception as e:
            st.warning(f"Could not load spotify_model_final, falling back to checkpoint: {e}")

    checkpoint_path = "./results/checkpoint-2813"
    if os.path.exists(checkpoint_path):
        try:
            model = AutoModelForSequenceClassification.from_pretrained(checkpoint_path)
            tokenizer = AutoTokenizer.from_pretrained("FacebookAI/roberta-base")
            return pipeline("text-classification", model=model, tokenizer=tokenizer, device=-1)
        except Exception as e:
            st.error(f"Could not load checkpoint: {e}")

    return None

@st.cache_data
def load_encoders():
    try:
        with open('label_encoder_after_proprocessing.pkl', 'rb') as f:
            le_second = pickle.load(f)
        with open('label_encoder.pkl', 'rb') as f:
            le_first = pickle.load(f)
        return le_first, le_second
    except:
        return None, None

@st.cache_data
def load_recommendation_data():
    if os.path.exists("spotify_dataset.csv"):
        return pd.read_csv("spotify_dataset.csv")
    return None

@st.cache_resource
def load_lyrics_index():
    """Fit TF-IDF on all song lyrics and build a song_id → lyrics lookup.
    Used to re-rank emotion-matched candidates by similarity to the user's lyrics."""
    if not os.path.exists("spotify_dataset.csv"):
        return None, None
    from sklearn.feature_extraction.text import TfidfVectorizer
    df_lyr = pd.read_csv("spotify_dataset.csv", usecols=["song", "Artist(s)", "text"])
    df_lyr["song_id"] = df_lyr["song"] + " - " + df_lyr["Artist(s)"]
    tfidf = TfidfVectorizer(max_features=10000, min_df=5, stop_words="english", sublinear_tf=True)
    tfidf.fit(df_lyr["text"].astype(str))
    lyrics_map = dict(zip(df_lyr["song_id"], df_lyr["text"].astype(str)))
    return tfidf, lyrics_map

def rerank_by_lyrics(user_lyrics, candidates, tfidf, lyrics_map, top_n=5):
    """Re-rank emotion-matched candidates by TF-IDF cosine similarity to user lyrics."""
    from sklearn.preprocessing import normalize
    if not candidates or tfidf is None:
        return candidates[:top_n]
    user_vec = normalize(tfidf.transform([user_lyrics]), norm="l2")
    scored = []
    for song_id in candidates:
        lyric = lyrics_map.get(song_id, "")
        if lyric:
            cand_vec = normalize(tfidf.transform([lyric]), norm="l2")
            sim = float(user_vec.dot(cand_vec.T).toarray()[0][0])
        else:
            sim = 0.0
        scored.append((song_id, sim))
    scored.sort(key=lambda x: -x[1])
    return [s for s, _ in scored[:top_n]]

@st.cache_resource
def load_knowledge_graph(mtime: float = 0.0):
    if os.path.exists("kg.gpickle"):
        try:
            return load_graph("kg.gpickle")
        except Exception as e:
            st.error(f"Error loading knowledge graph: {e}")
            return None
    return None

def predict_emotion(text, classifier, le_first, le_second):
    """Returns (top_emotion, top_score, top_index, all_emotions).
    all_emotions is a list of (emotion, score, index) for the top-3 predictions,
    used for confidence-weighted blending when the top score is low."""
    if classifier and le_first and le_second:
        results = classifier(text, truncation=True, max_length=512, top_k=3)
        all_emotions = []
        for r in results:
            try:
                idx = int(r['label'].split("_")[1])
                cat_id = le_second.inverse_transform([idx])[0]
                emo = le_first.inverse_transform([cat_id])[0]
                all_emotions.append((emo, r['score'], str(idx)))
            except Exception:
                pass
        if not all_emotions:
            import random
            mock = random.choice(get_mock_emotions())
            return mock, 0.5, None, [(mock, 0.5, None)]
        top_emotion, top_score, top_index = all_emotions[0]
        return top_emotion, top_score, top_index, all_emotions
    else:
        import random
        mock = random.choice(get_mock_emotions())
        return mock, 0.5, None, [(mock, 0.5, None)]

def build_emotion_index_map(le_first, le_second):
    """Map every emotion string → its model label index (str), for KG lookup."""
    result = {}
    if le_first is None or le_second is None:
        return result
    for model_idx, category_id in enumerate(le_second.classes_):
        try:
            emotion = le_first.inverse_transform([category_id])[0]
            result[emotion] = str(model_idx)
        except Exception:
            pass
    return result

def get_recommendations(df, emotion):
    if df is not None and "emotion" in df.columns:
        df_sorted = df[df["emotion"] == emotion]
        if not df_sorted.empty:
            top_by_sent = df_sorted.sort_values(by="Similarity Score 1", ascending=False)
            sample = top_by_sent.sample(n=min(5, len(top_by_sent)))
            return (sample['Artist(s)'] + " - " + sample['song']).tolist()
    return []

def show_song_cards(recs, kg, source):
    st.caption(f"Source: {source}")
    for i, song in enumerate(recs):
        st.write(f"{i+1}. {song}")

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Emotion Predictor", "Song Recommendations", "Knowledge Graph", "About"])

# --- APP LAYOUT ---
st.title("Emotion-Based Music Discovery")

classifier = load_model()
le_first, le_second = load_encoders()
tfidf_index, lyrics_map = load_lyrics_index()
df_rec = load_recommendation_data()
_kg_mtime = os.path.getmtime("kg.gpickle") if os.path.exists("kg.gpickle") else 0.0
kg = load_knowledge_graph(_kg_mtime)
emotion_index_map = build_emotion_index_map(le_first, le_second)

if page == "Emotion Predictor":
    st.header("1. Predict Emotion from Lyrics")

    lyrics_input = st.text_area(
        "Paste lyrics or any text here:",
        height=200,
        placeholder="Type something emotional...",
    )

    btn_col, shuf_col = st.columns([3, 1])
    analyze_btn = btn_col.button("Analyze Lyrics", use_container_width=True)
    shuffle_btn  = shuf_col.button("Shuffle", use_container_width=True, key="shuf_ep",
                                   disabled="ep_result" not in st.session_state)

    if analyze_btn:
        if lyrics_input.strip():
            with st.spinner("Analyzing emotion..."):
                st.session_state["ep_result"] = predict_emotion(
                    lyrics_input, classifier, le_first, le_second
                )
                st.session_state["ep_offset"] = 0
        else:
            st.warning("Please enter some text first.")

    if shuffle_btn:
        st.session_state["ep_offset"] = st.session_state.get("ep_offset", 0) + 1

    # --- Results ---
    if "ep_result" in st.session_state:
        emotion, score, sentiment_index, all_emotions = st.session_state["ep_result"]
        offset = st.session_state.get("ep_offset", 0)

        st.divider()

        # Normalise displayed emotion labels to match KG node names
        display_emotion = _SENTIMENT_NORM.get(emotion, emotion)

        # Main prediction
        st.subheader(f"Predicted Emotion: **{display_emotion}**")

        # Top-3 emotion breakdown
        st.write("**Emotion breakdown:**")
        for emo, emo_score, _ in all_emotions:
            display_emo = _SENTIMENT_NORM.get(emo, emo)
            c1, c2, c3 = st.columns([2, 6, 1])
            c1.write(display_emo)
            c2.progress(float(emo_score))
            c3.write(f"{emo_score:.0%}")

        st.divider()
        st.subheader("2. Recommended Songs")

        BLEND_THRESHOLD = 0.65
        CANDIDATE_N = 30  # fetch a large pool then re-rank by lyric similarity
        recs = []
        source = "csv"
        if kg is not None:
            if score < BLEND_THRESHOLD and len(all_emotions) > 1:
                primary_emo, _, primary_idx     = all_emotions[0]
                secondary_emo, _, secondary_idx = all_emotions[1]
                st.caption(
                    f"Confidence is split — blending {primary_emo} ({score:.0%}) "
                    f"and {secondary_emo} ({all_emotions[1][1]:.0%}) recommendations."
                )
                primary_pool = (
                    get_recommendations_by_sentiment(kg, primary_emo, top_n=CANDIDATE_N, offset=offset) or
                    get_recommendations_by_sentiment(kg, primary_idx, top_n=CANDIDATE_N, offset=offset)
                )
                secondary_pool = (
                    get_recommendations_by_sentiment(kg, secondary_emo, top_n=CANDIDATE_N, offset=offset) or
                    get_recommendations_by_sentiment(kg, secondary_idx, top_n=CANDIDATE_N, offset=offset)
                )
                seen = set()
                combined = []
                for rec in primary_pool + secondary_pool:
                    if rec not in seen:
                        combined.append(rec)
                        seen.add(rec)
                recs = rerank_by_lyrics(lyrics_input, combined, tfidf_index, lyrics_map, top_n=5)
            else:
                pool = (
                    get_recommendations_by_sentiment(kg, emotion, top_n=CANDIDATE_N, offset=offset) or
                    (get_recommendations_by_sentiment(kg, sentiment_index, top_n=CANDIDATE_N, offset=offset) if sentiment_index else [])
                )
                recs = rerank_by_lyrics(lyrics_input, pool, tfidf_index, lyrics_map, top_n=5)
            if recs:
                source = "knowledge graph"

        if not recs:
            recs = get_recommendations(df_rec, emotion)
            source = "csv"

        if not recs:
            st.warning(f"No recommendations found for emotion: {emotion}")
        else:
            show_song_cards(recs, kg, source)

elif page == "Song Recommendations":
    st.header("Song Recommendations")

    tab_emotion, tab_song, tab_artist = st.tabs(
        ["By Emotion", "By Song", "By Artist"]
    )

    with tab_emotion:
        st.write("Describe how you're feeling and we'll find songs to match.")

        mood_input = st.text_area(
            "How are you feeling right now?",
            height=100,
            placeholder="e.g. I feel restless and a little melancholic, like something is missing...",
            key="mood_input",
        )

        genre_nodes = sorted([
            n for n in (kg.nodes if kg else [])
            if isinstance(n, str)
            and kg.nodes[n].get("type") == "genre"
            and kg.degree(n) >= 50
        ]) if kg else []
        sel_genre = st.selectbox(
            "Preferred genre (optional):",
            ["Any genre"] + genre_nodes,
            key="sel_genre"
        )
        genre_filter = None if sel_genre == "Any genre" else sel_genre

        btn_col, shuf_col = st.columns([3, 1])
        get_btn  = btn_col.button("Get Recommendations", key="btn_emotion")
        shuf_btn = shuf_col.button("Shuffle", key="shuf_emotion")

        if get_btn:
            if mood_input.strip():
                with st.spinner("Analysing your mood..."):
                    st.session_state["emotion_tab_result"] = predict_emotion(
                        mood_input, classifier, le_first, le_second
                    )
                    st.session_state["emotion_tab_mood"] = mood_input
                    st.session_state["emotion_offset"]   = 0
                st.rerun()
            else:
                st.warning("Please describe how you're feeling.")

        if shuf_btn:
            if "emotion_tab_result" in st.session_state:
                st.session_state["emotion_offset"] = st.session_state.get("emotion_offset", 0) + 1
            else:
                st.warning("Please get recommendations first.")

        if "emotion_tab_result" in st.session_state:
            emotion, score, sentiment_index, _ = st.session_state["emotion_tab_result"]
            saved_mood = st.session_state.get("emotion_tab_mood", "")
            offset     = st.session_state.get("emotion_offset", 0)

            CANDIDATE_N = 30
            candidates = []
            if kg is not None:
                candidates = (
                    get_recommendations_by_sentiment(kg, emotion, top_n=CANDIDATE_N,
                                                     genre_filter=genre_filter, offset=offset) or
                    (get_recommendations_by_sentiment(kg, sentiment_index, top_n=CANDIDATE_N,
                                                      genre_filter=genre_filter, offset=offset)
                     if sentiment_index else [])
                )

            recs = rerank_by_lyrics(saved_mood, candidates, tfidf_index, lyrics_map, top_n=5)

            if not recs:
                recs = get_recommendations(df_rec, emotion)
                source = "csv"
            else:
                source = "knowledge graph"

            if not recs:
                st.warning(f"No songs found for emotion: {emotion}")
            else:
                show_song_cards(recs, kg, source)

    with tab_song:
        st.write("Find songs similar to a given song using the knowledge graph.")

        song_search = st.text_input("Search for a song:", placeholder="e.g. Bohemian Rhapsody", key="song_search")

        selected_song = None
        if kg is not None and song_search.strip():
            matches = [
                n for n in kg.nodes
                if isinstance(n, str)
                and kg.nodes[n].get("type") == "song"
                and song_search.lower() in n.lower()
            ][:50]
            if matches:
                selected_song = st.selectbox("Select a song:", sorted(matches), key="song_select")
            else:
                st.caption("No songs found — try a different search term.")

        btn_col2, shuf_col2 = st.columns([3, 1])
        song_btn  = btn_col2.button("Get Recommendations", key="btn_song", disabled=selected_song is None)
        song_shuf = shuf_col2.button("Shuffle", key="shuf_song", disabled=st.session_state.get("song_selected") is None)

        if song_btn:
            st.session_state["song_offset"] = 0
            st.session_state["song_selected"] = selected_song
        if song_shuf:
            st.session_state["song_offset"] = st.session_state.get("song_offset", 0) + 1

        active_song = st.session_state.get("song_selected")
        if (song_btn or song_shuf) and active_song:
            offset = st.session_state.get("song_offset", 0)
            with st.spinner("Searching..."):
                recs = kg_get_song_recs(kg, active_song, top_n=5, offset=offset)

            if not recs:
                st.warning(f"No recommendations found for '{active_song}'.")
            else:
                title, artist = (active_song.rsplit(" - ", 1) + [""])[:2]
                st.success(f"Songs similar to '{title}' by {artist}:")
                show_song_cards(recs, kg, "knowledge graph")

    with tab_artist:
        st.write("Find songs similar to a given artist's style.")

        artist_search = st.text_input("Search for an artist:", placeholder="e.g. The Beatles", key="artist_search")

        selected_artist = None
        if kg is not None and artist_search.strip():
            matches = sorted([
                n for n in kg.nodes
                if isinstance(n, str)
                and kg.nodes[n].get("type") == "artist"
                and artist_search.lower() in n.lower()
            ])[:50]
            if matches:
                selected_artist = st.selectbox("Select an artist:", matches, key="artist_select")
            else:
                st.caption("No artists found — try a different search term.")

        emotion_options_ar = ["Any emotion"] + (sorted(emotion_index_map.keys()) if emotion_index_map else [])
        sel_emotion_ar     = st.selectbox("Filter by emotion (optional):", emotion_options_ar, key="artist_emotion")
        emotion_filter_ar  = None if sel_emotion_ar == "Any emotion" else sel_emotion_ar

        btn_col3, shuf_col3 = st.columns([3, 1])
        artist_btn  = btn_col3.button("Get Recommendations", key="btn_artist", disabled=selected_artist is None)
        artist_shuf = shuf_col3.button("Shuffle", key="shuf_artist")

        if artist_btn:
            st.session_state["artist_offset"]   = 0
            st.session_state["artist_selected"]  = selected_artist
            st.session_state["artist_emotion_f"] = emotion_filter_ar
        if artist_shuf:
            if "artist_selected" in st.session_state:
                st.session_state["artist_offset"] = st.session_state.get("artist_offset", 0) + 1
            else:
                st.warning("Please get recommendations first.")

        active_artist   = st.session_state.get("artist_selected")
        active_emotion  = st.session_state.get("artist_emotion_f")

        if active_artist and (artist_btn or artist_shuf):
            offset = st.session_state.get("artist_offset", 0)
            with st.spinner("Searching..."):
                recs = get_recommendations_by_artist(
                    kg, active_artist,
                    sentiment_node=active_emotion,
                    top_n=5, offset=offset
                )
            if not recs:
                st.warning(f"No recommendations found for '{active_artist}'.")
            else:
                st.success(f"Songs similar to {active_artist}'s style:")
                show_song_cards(recs, kg, "knowledge graph")

                # Similar artists: traverse the full FEATURE_SIMILAR graph
                # across ALL songs by this artist, not just the 5 recommendations
                similar = get_similar_artists(kg, active_artist, top_n=5)
                if similar:
                    st.divider()
                    st.write("**Similar artists** (based on audio profile across full catalogue):")
                    for a, cnt in similar:
                        st.write(f"- {a} ({cnt} shared audio connections)")


elif page == "Knowledge Graph":
    st.header("Knowledge Graph Visualization")

    G = kg

    if G is None:
        st.warning("Knowledge graph not found. Please generate kg.gpickle first.")
    else:
        st.write("Explore relationships between songs, artists, genres, and emotions.")

        st.subheader("Graph Controls")

        node_types = ["all", "song", "artist", "genre", "sentiment"]
        selected_type = st.selectbox("Filter by node type:", node_types)

        if selected_type == "all":
            filtered_nodes = list(G.nodes)
        else:
            filtered_nodes = [
                n for n, d in G.nodes(data=True)
                if d.get("type") == selected_type
            ]

        search_query = st.text_input("Search nodes:", placeholder="Type to filter...")
        if search_query:
            filtered_nodes = [n for n in filtered_nodes if search_query.lower() in str(n).lower()]

        filtered_nodes = filtered_nodes[:500]

        if not filtered_nodes:
            st.warning("No nodes match your search.")
        else:
            # Persist the centre node across reruns so clicking a node re-centres the graph.
            # Only reset when the stored node is no longer in the graph at all — NOT just
            # because it fell outside the current filter/search list.
            if "kg_center" not in st.session_state or st.session_state["kg_center"] not in G.nodes:
                st.session_state["kg_center"] = filtered_nodes[0]

            # Always keep the current centre in the dropdown even if it was filtered out,
            # so navigating to a neighbour node outside the filter still works.
            center_node = st.session_state["kg_center"]
            if center_node not in filtered_nodes:
                select_list = [center_node] + filtered_nodes
            else:
                select_list = filtered_nodes

            default_idx = select_list.index(center_node)
            selected_node = st.selectbox("Select a node to explore:", select_list, index=default_idx)
            st.session_state["kg_center"] = selected_node

            depth = st.slider("Graph depth:", 1, 3, 2)
            max_nodes = st.slider("Max nodes:", 10, 500, 40)

            ALL_RELATIONS = ["SIMILAR_TO", "FEATURE_SIMILAR", "BY_ARTIST", "HAS_GENRE", "HAS_SENTIMENT"]
            selected_relations = st.multiselect(
                "Show connection types:",
                ALL_RELATIONS,
                default=["FEATURE_SIMILAR", "BY_ARTIST", "HAS_GENRE"],
                help="SIMILAR_TO edges are undirected — small artists who cite a song as similar "
                     "appear as neighbours, causing unrelated artists to show up at higher depths. "
                     "HAS_SENTIMENT connects to hub nodes with thousands of songs — "
                     "enabling it at depth > 1 will flood the graph.",
            )
            selected_relations_set = set(selected_relations)

            nodes_to_include = set([selected_node])
            edges_to_include = set()
            current_layer = set([selected_node])

            # Artist nodes are also hubs (all songs by an artist).  We show the
            # edge TO an artist node but don't expand outward FROM it — otherwise
            # increasing depth pulls in every song by that artist.
            HUB_TYPES = {"genre", "sentiment", "artist"}

            for _ in range(depth):
                next_layer = set()
                for node in current_layer:
                    for neighbor in G.neighbors(node):
                        if len(nodes_to_include) >= max_nodes:
                            break
                        edge_data = G.get_edge_data(node, neighbor) or {}
                        relation  = edge_data.get("relation", "")
                        # Skip edge types the user has deselected
                        if relation not in selected_relations_set:
                            continue

                        nodes_to_include.add(neighbor)
                        edges_to_include.add((node, neighbor))
                        # Don't expand further FROM hub nodes
                        neighbor_type = G.nodes.get(neighbor, {}).get("type") if isinstance(neighbor, str) else None
                        if neighbor_type not in HUB_TYPES:
                            next_layer.add(neighbor)
                current_layer = next_layer

            subgraph = G.edge_subgraph(edges_to_include).copy()
            if selected_node not in subgraph:
                subgraph.add_node(selected_node, **G.nodes[selected_node])

            NODE_COLORS = {
                "song": "#1DB954",
                "artist": "#FFD700",
                "genre": "#8A2BE2",
                "sentiment": "#FF4B4B"
            }
            EDGE_COLORS = {
                "SIMILAR_TO":     "#1DB954",
                "FEATURE_SIMILAR":"#17a589",
                "BY_ARTIST":      "#FFD700",
                "HAS_GENRE":      "#8A2BE2",
                "HAS_SENTIMENT":  "#FF4B4B",
            }
            BG = "#0e1117"

            # Kamada-Kawai gives more even spacing; fall back to spring for large graphs
            try:
                pos = nx.kamada_kawai_layout(subgraph)
            except Exception:
                pos = nx.spring_layout(subgraph, seed=42, k=1.5)

            # Degree-based node sizing — more connections = larger node
            degrees = dict(subgraph.degree())

            # Edge traces — coloured by relation type
            edge_traces = []
            for u, v, data in subgraph.edges(data=True):
                x0, y0 = pos[u]
                x1, y1 = pos[v]
                relation = data.get("relation", "")
                color = EDGE_COLORS.get(relation, "#555555")
                width = 2 if relation == "SIMILAR_TO" else 1
                edge_traces.append(go.Scatter(
                    x=[x0, x1, None],
                    y=[y0, y1, None],
                    mode="lines",
                    line=dict(width=width, color=color),
                    hoverinfo="text",
                    hovertext=relation,
                    showlegend=False,
                    opacity=0.6
                ))

            # Node traces — one per type for the legend
            nodes_by_type = defaultdict(list)
            for n, data in subgraph.nodes(data=True):
                nodes_by_type[data.get("type", "unknown")].append((n, data))

            node_traces = []
            for node_type, node_list in nodes_by_type.items():
                node_x = [pos[n][0] for n, _ in node_list]
                node_y = [pos[n][1] for n, _ in node_list]

                # Size: selected node largest, others scaled by degree (capped)
                sizes = []
                for n, _ in node_list:
                    if n == selected_node:
                        sizes.append(30)
                    else:
                        sizes.append(min(8 + degrees.get(n, 1) * 2, 24))

                border_widths = [3 if n == selected_node else 1 for n, _ in node_list]
                border_colors = ["white" if n == selected_node else "#222222" for n, _ in node_list]

                # Short label shown on the chart; full name in hover
                labels = [n[:20] + "…" if len(n) > 20 else n for n, _ in node_list]

                hover_texts = []
                for n, data in node_list:
                    if node_type == "song":
                        if " - " in n:
                            song_title, artist_name = n.rsplit(" - ", 1)
                            parts = [f"<b>{song_title}</b>", f"Artist: {artist_name}"]
                        else:
                            parts = [f"<b>{n}</b>"]

                        genres   = [nb for nb in G.neighbors(n) if isinstance(nb, str) and G.nodes.get(nb, {}).get("type") == "genre"]
                        emotions = [nb for nb in G.neighbors(n) if isinstance(nb, str) and G.nodes.get(nb, {}).get("type") == "sentiment"]
                        if genres:
                            parts.append(f"Genre: {', '.join(genres)}")
                        if emotions:
                            parts.append(f"Emotion: {emotions[0]}")

                        conf = data.get("emotion_confidence")
                        if conf is not None:
                            parts.append(f"Emotion match: top {100 - float(conf)*100:.0f}% of {emotions[0] if emotions else 'emotion'} songs")

                        if n == selected_node:
                            parts.append("(selected)")
                        else:
                            # Direct FEATURE_SIMILAR connection to center node
                            direct = G.get_edge_data(selected_node, n)
                            if direct and direct.get("relation") == "FEATURE_SIMILAR":
                                parts.append(f"Similarity to center: {direct['weight']:.3f}")
                            else:
                                # Indirect node — show highest FEATURE_SIMILAR weight in subgraph
                                best = max(
                                    (subgraph.get_edge_data(n, nb, {}).get("weight", 0)
                                     for nb in subgraph.neighbors(n)
                                     if subgraph.get_edge_data(n, nb, {}).get("relation") == "FEATURE_SIMILAR"),
                                    default=None
                                )
                                if best is not None:
                                    parts.append(f"Similarity (local): {best:.3f}")

                    elif node_type == "artist":
                        parts = [f"<b>{n}</b>"]
                        parts.append(f"Songs in dataset: {G.degree(n)}")

                    elif node_type == "genre":
                        parts = [f"<b>{n}</b>", "Genre"]
                        parts.append(f"Songs with this genre: {G.degree(n)}")

                    elif node_type == "sentiment":
                        parts = [f"<b>{n}</b>", "Emotion"]
                        parts.append(f"Songs with this emotion: {G.degree(n)}")

                    else:
                        parts = [f"<b>{n}</b>", f"Connections: {degrees.get(n, 0)}"]

                    hover_texts.append("<br>".join(parts))

                node_traces.append(go.Scatter(
                    x=node_x,
                    y=node_y,
                    mode="markers+text",
                    name=node_type,
                    text=labels,
                    customdata=[n for n, _ in node_list],
                    textposition="top center",
                    textfont=dict(size=9, color="#dddddd"),
                    marker=dict(
                        size=sizes,
                        color=NODE_COLORS.get(node_type, "#CCCCCC"),
                        line=dict(width=border_widths, color=border_colors),
                        opacity=0.9
                    ),
                    hoverinfo="text",
                    hovertext=hover_texts
                ))

            fig = go.Figure(
                data=edge_traces + node_traces,
                layout=go.Layout(
                    height=700,
                    showlegend=True,
                    hovermode="closest",
                    margin=dict(b=20, l=5, r=5, t=5),
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    paper_bgcolor=BG,
                    plot_bgcolor=BG,
                    font=dict(color="#dddddd"),
                    legend=dict(
                        title="Node Type",
                        bgcolor="rgba(255,255,255,0.05)",
                        bordercolor="#444444",
                        borderwidth=1
                    )
                )
            )

            st.caption("Click any node to re-centre the graph on it.")
            event = st.plotly_chart(fig, use_container_width=True, on_select="rerun", selection_mode="points")

            if event and event.selection and event.selection.points:
                clicked = event.selection.points[0].get("customdata")
                # In some Streamlit/Plotly versions customdata comes back as a list
                if isinstance(clicked, list):
                    clicked = clicked[0] if clicked else None
                if clicked and clicked in G.nodes and clicked != selected_node:
                    st.session_state["kg_center"] = clicked
                    st.rerun()

            st.divider()
            st.subheader("Node Details")
            node_data = G.nodes[selected_node]
            st.write(f"**Node:** {selected_node}")
            st.write(f"**Type:** {node_data.get('type', 'unknown')}")

            st.write("### Connected Nodes")
            _grouped = defaultdict(list)
            for _n in G.neighbors(selected_node):
                _rel  = (G.get_edge_data(selected_node, _n) or {}).get("relation", "")
                _type = G.nodes.get(_n, {}).get("type", "unknown")
                _grouped[_type].append((_n, _rel))

            for _type in ["artist", "genre", "sentiment", "song"]:
                if _type not in _grouped:
                    continue
                _items = _grouped[_type]
                st.write(f"**{_type.capitalize()}s** ({len(_items)})")
                for _n, _rel in _items[:10]:
                    st.write(f"&nbsp;&nbsp;&nbsp;{_n}")

elif page == "About":
    st.header("About this Project")
    st.markdown("""
    This app uses a fine-tuned **RoBERTa** model to classify the emotion of song lyrics and
    recommends similar songs through a **Knowledge Graph** built from computed audio features,
    lyrical content, genre, and emotion. Spotify's pre-built similar-song data is present in
    the graph but is not used for recommendation scoring — all ranking is derived from our
    own computed signals.

    ### Tech Stack
    - **Streamlit** — web interface
    - **Hugging Face Transformers** — RoBERTa emotion classifier (fine-tuned on Spotify lyrics)
    - **NetworkX** — knowledge graph construction and querying
    - **Plotly** — interactive knowledge graph visualisation
    - **scikit-learn** — TF-IDF lyric similarity, k-NN audio/lyric edges, emotion confidence scoring
    - **Pandas** — dataset handling (551,443 songs)

    ### Knowledge Graph Structure
    Each song node connects to:
    - **FEATURE_SIMILAR** edges — within-group (genre × emotion) k-NN on 9 Spotify audio
      features (Energy, Danceability, Speechiness, Liveness, Acousticness, Instrumentalness,
      Positiveness, Tempo, Loudness). Timbral features (Speechiness, Liveness, Acousticness,
      Instrumentalness) are weighted ×2 before normalisation.
    - **LYRIC_SIMILAR** edges — within-group (genre × emotion) k-NN on TF-IDF lyric vectors,
      capturing what songs talk about rather than how they sound.
    - **HAS_GENRE** edges — one edge per individual genre tag. Compound tags such as
      *rock,alternative rock,shoegaze* are split and hyphen-normalised
      (e.g. *hip-hop* → *hip hop*) so variants merge into a single node.
    - **HAS_SENTIMENT** edges — normalised emotion labels (duplicates such as
      *anger*/*angry* and *love*/*Love* are merged into a single node per emotion).

    ### How Recommendations Work
    1. **Predict** — lyrics or a mood description are passed through RoBERTa to predict
       an emotion with a confidence score. Emotion confidence is a percentile rank within
       the emotion cluster, computed via TF-IDF cosine similarity to the cluster centroid.
    2. **Score** — candidate songs are ranked by a weighted combination of:
       - Audio similarity (FEATURE_SIMILAR ×4.0 direct, ×2.0 two-hop)
       - Lyric similarity (LYRIC_SIMILAR ×0.8)
       - Genre match (+0.5 per shared genre node)
       - Emotion match (+2.5 × emotion confidence percentile)
       - Genre + emotion combo bonus (+1.5 × emotion confidence)
    3. **Re-rank** — on the Emotion Predictor and By Emotion tabs, the top 30 scored
       candidates are re-ranked by TF-IDF cosine similarity between the user's
       lyrics or mood description and each candidate song's lyrics.
    """)

    st.divider()
    st.subheader("System Stats")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset Size", f"{len(df_rec):,} songs" if df_rec is not None else "Not loaded")
    col2.metric("Emotion Classes", len(le_first.classes_) if le_first is not None else "N/A")
    col3.metric("KG Nodes", f"{kg.number_of_nodes():,}" if kg is not None else "Not loaded")
    col4.metric("KG Edges", f"{kg.number_of_edges():,}" if kg is not None else "Not loaded")

    if df_rec is not None and "emotion" in df_rec.columns:
        st.divider()
        st.subheader("Emotion Distribution")
        st.bar_chart(df_rec["emotion"].value_counts())

st.sidebar.divider()
st.sidebar.caption("Status:")
if classifier:
    st.sidebar.success("Model: Loaded")
else:
    st.sidebar.warning("Model: Using Mock (Not found)")

if df_rec is not None:
    st.sidebar.success("Dataset: Loaded")
else:
    st.sidebar.warning("Dataset: Not found")

if kg is not None:
    st.sidebar.success("Knowledge Graph: Loaded")
else:
    st.sidebar.warning("Knowledge Graph: Not found")
