import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from transformers import pipeline
from streamlit_agraph import agraph, Node, Edge, Config

# --- CONFIGURATION ---
st.set_page_config(page_title="Emotion Classified Music Recommendations", page_icon="🎵", layout="wide")

# --- MOCK DATA GENERATOR ---
def get_mock_emotions():
    return ["Happy", "Sad", "Energetic", "Calm", "Angry"]

def get_mock_recommendations(emotion):
    mocks = {
        "Happy": ["Happy - Pharrell Williams", "Can't Stop the Feeling! - Justin Timberlake", "Walking on Sunshine - Katrina & The Waves"],
        "Sad": ["Someone Like You - Adele", "Fix You - Coldplay", "Yesterday - The Beatles"],
        "Energetic": ["Eye of the Tiger - Survivor", "Thunderstruck - AC/DC", "Stronger - Kanye West"],
        "Calm": ["Weightless - Marconi Union", "Claire de Lune - Debussy", "Sunrise - Norah Jones"],
        "Angry": ["Killing in the Name - Rage Against the Machine", "Break Stuff - Limp Bizkit", "In the End - Linkin Park"]
    }
    return mocks.get(emotion, ["Song A", "Song B", "Song C"])

# --- CORE LOGIC ---

@st.cache_resource
def load_model():
    model_path = "./spotify_model_final"
    if os.path.exists(model_path):
        try:
            return pipeline("text-classification", model=model_path, device=-1)
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None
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

def predict_emotion(text, classifier, le_first, le_second):
    if classifier and le_first and le_second:
        result = classifier(text, truncation=True, max_length=512)
        label = result[0]['label']
        index = int(label.split("_")[1])
        category_id = le_second.inverse_transform([index])[0]
        emotion = le_first.inverse_transform([category_id])[0]
        return emotion, result[0]['score']
    else:
        # Mock prediction logic for demo
        emotions = get_mock_emotions()
        import random
        return random.choice(emotions), 0.5

def get_recommendations(df, emotion):
    if df is not None and "emotion" in df.columns:
        df_sorted = df[df["emotion"] == emotion]
        if not df_sorted.empty:
            top_by_sent = df_sorted.sort_values(by="Similarity Score 1", ascending=False)
            res = top_by_sent.head(20)
            sample = res.sample(n=min(5, len(res)))
            return (sample['Artist(s)'] + " - " + sample['song']).tolist()
    
    return get_mock_recommendations(emotion)

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Emotion Predictor", "Song Recommendations", "Knowledge Graph", "About"])

# --- APP LAYOUT ---
st.title("🎵 Emotion-Based Music Discovery")

classifier = load_model()
le_first, le_second = load_encoders()
df_rec = load_recommendation_data()

if page == "Emotion Predictor":
    st.header("1. Predict Emotion from Lyrics")
    lyrics_input = st.text_area("Paste lyrics or any text here:", height=200, placeholder="Type something emotional...")
    
    if st.button("Analyze Lyrics"):
        if lyrics_input.strip():
            with st.spinner("Analyzing emotion..."):
                emotion, score = predict_emotion(lyrics_input, classifier, le_first, le_second)
                st.subheader(f"Predicted Emotion: **{emotion}**")
                st.info(f"Confidence Score: {score:.2f}")
                
                st.divider()
                st.header("2. Recommended Songs")
                recs = get_recommendations(df_rec, emotion)
                for i, song in enumerate(recs):
                    st.write(f"{i+1}. {song}")
        else:
            st.warning("Please enter some text first.")

elif page == "Song Recommendations":
    st.header("🎵 Emotion-Based Recommendations")

    if df_rec is None:
        st.error("Dataset not loaded. Please check spotify_dataset.csv")
    else:
        st.write("Get recommendations based on dataset similarity + emotion labels.")

        # --- Emotion selection ---
        selected_emotion = st.selectbox(
            "Select an emotion:",
            get_mock_emotions()
        )

        if st.button("Get Recommendations"):
            with st.spinner("Fetching recommendations..."):

                recs = get_recommendations(df_rec, selected_emotion)

                if not recs:
                    st.warning(f"No songs found for emotion: {selected_emotion}")
                else:
                    st.success(f"Top picks for '{selected_emotion}':")

                    for i, song in enumerate(recs):
                        st.write(f"{i+1}. 🎧 {song}")

elif page == "Knowledge Graph":
    st.header("Knowledge Graph Visualization")

    # load graph
    @st.cache_resource
    def load_knowledge_graph():
        if os.path.exists("kg.gpickle"):
            try:
                with open("kg.gpickle", "rb") as f:
                    return pickle.load(f)
            except Exception as e:
                st.error(f"Error loading graph: {e}")
                return None
        return None

    G = load_knowledge_graph()

    if G is None:
        st.warning("Knowledge graph not found. Please generate kg.gpickle first.")
    else:
        st.write("Explore relationships between songs, artists, genres, and emotions.")

        # controls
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

        filtered_nodes = filtered_nodes[:500]

        selected_node = st.selectbox("Select a node to explore:", filtered_nodes)

        depth = st.slider("Graph depth:", 1, 2, 1)
        max_nodes = st.slider("Max nodes:", 10, 100, 40)

        # build subgraph
        nodes_to_include = set([selected_node])
        edges_to_include = set()

        current_layer = set([selected_node])

        for _ in range(depth):
            next_layer = set()

            for node in current_layer:
                neighbors = list(G.neighbors(node))

                for neighbor in neighbors:
                    if len(nodes_to_include) >= max_nodes:
                        break

                    nodes_to_include.add(neighbor)
                    next_layer.add(neighbor)

                    # ✅ Keep edges explicitly
                    edges_to_include.add((node, neighbor))

            current_layer = next_layer

        subgraph = G.edge_subgraph(edges_to_include).copy()

        if selected_node not in subgraph:
            subgraph.add_node(selected_node, **G.nodes[selected_node])

        # visualization
        nodes = []
        edges = []

        color_map = {
            "song": "#1DB954",
            "artist": "#FFD700",
            "genre": "#8A2BE2",
            "sentiment": "#FF4B4B"
        }

        for n, data in subgraph.nodes(data=True):
            node_type = data.get("type", "unknown")

            nodes.append(
                Node(
                    id=n,
                    label=n[:40],
                    size=15 if n == selected_node else 10,
                    color=color_map.get(node_type, "#CCCCCC"),
                    font={"size": 5, "color": "#ffffff"}
                )
            )

        for u, v, data in subgraph.edges(data=True):
            edges.append(
                Edge(
                    source=u,
                    target=v,
                    label="",
                    title=data.get("relation", "") ,
                    width=2 if data.get("relation") == "SIMILAR_TO" else 1
                )
            )

        config = Config(
            width=1000,
            height=650,
            directed=False,
            physics=False,
            nodeSpacing=100000,
            levelSeparation=100,
            nodeHighlightBehavior=True,
            highlightColor="#F7A7A7",
            hierarchical=False
        )

        agraph(nodes=nodes, edges=edges, config=config)

        # node details
        st.divider()
        st.subheader("Node Details")

        node_data = G.nodes[selected_node]

        st.write(f"**Node:** {selected_node}")
        st.write(f"**Type:** {node_data.get('type', 'unknown')}")

        if node_data.get("type") == "song":
            st.write("### Audio Features")
            st.write(f"Tempo: {node_data.get('tempo', 'N/A')}")
            st.write(f"Energy: {node_data.get('energy', 'N/A')}")
            st.write(f"Danceability: {node_data.get('danceability', 'N/A')}")
            st.write(f"Positiveness: {node_data.get('positiveness', 'N/A')}")

        st.write("### Connected Nodes")
        neighbors = list(G.neighbors(selected_node))[:10]

        for n in neighbors:
            edge_data = G.get_edge_data(selected_node, n)
            relation = edge_data.get("relation", "")
            st.write(f"- {n} ({relation})")

elif page == "About":
    st.header("About this Project")
    st.markdown("""
    This prototype uses a fine-tuned **RoBERTa** model to predict emotions from text (lyrics) and matches them with a Spotify dataset.
    
    ### Tech Stack:
    - **Streamlit**: For the web interface.
    - **Hugging Face Transformers**: Emotion classification model.
    - **Pandas**: Data handling.
    - **Streamlit-Agraph**: Knowledge Graph visualization.
    """)

st.sidebar.divider()
st.sidebar.caption("Status:")
if classifier:
    st.sidebar.success("Model: Loaded")
else:
    st.sidebar.warning("Model: Using Mock (Not found)")

if df_rec is not None:
    st.sidebar.success("Dataset: Loaded")
else:
    st.sidebar.warning("Dataset: Using Mock (Not found)")
