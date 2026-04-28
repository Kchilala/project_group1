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
        return random.choice(emotions), 0.95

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
page = st.sidebar.radio("Go to", ["Emotion Predictor", "Song Recommendations", "Knowledge Graph (WIP)", "About"])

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
    st.header("Direct Recommendations")
    selected_emotion = st.selectbox("Select an emotion to get music for:", get_mock_emotions())
    
    if st.button("Get Recommendations"):
        recs = get_recommendations(df_rec, selected_emotion)
        st.success(f"Top picks for '{selected_emotion}':")
        for i, song in enumerate(recs):
            st.write(f"{i+1}. {song}")

elif page == "Knowledge Graph (WIP)":
    st.header("Knowledge Graph Visualization")
    st.write("This is a preview of how the knowledge graph could connect emotions, artists, and songs.")
    
    # Simple Mock Graph
    nodes = []
    edges = []
    
    emotions = get_mock_emotions()
    for emo in emotions:
        nodes.append(Node(id=emo, label=emo, size=400, color="#FF4B4B"))
        songs = get_mock_recommendations(emo)
        for song in songs:
            nodes.append(Node(id=song, label=song, size=200, color="#1DB954"))
            edges.append(Edge(source=emo, target=song, label="recommends"))

    config = Config(width=900, height=600, directed=True, nodeHighlightBehavior=True, highlightColor="#F7A7A7")
    
    return_value = agraph(nodes=nodes, edges=edges, config=config)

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
