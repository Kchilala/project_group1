import pandas as pd
import tkinter as tk
from tkinter import messagebox
from transformers import pipeline
import pickle
import os
from knowledge_graph_query import load_graph, get_recommendations_by_sentiment

df = pd.read_csv("cleaned_dataset_spotify.csv", nrows=50000)
df_recommendation = pd.read_csv(r"C:\Users\ninog\Desktop\spotify_dataset.csv")
classifier = pipeline("text-classification", model="./spotify_model_final", device=-1)

with open('label_encoder_after_proprocessing.pkl', 'rb') as f:
    le_second = pickle.load(f)

with open('label_encoder.pkl', 'rb') as f:
    le_first = pickle.load(f)

kg = None
if os.path.exists("kg.gpickle"):
    print("loading knowledge graph...")
    kg = load_graph("kg.gpickle")
    print("knowledge graph loaded.")

def predict_emotion(text):
    result = classifier(text, truncation=True, max_length=512)
    label = result[0]['label']

    index = int(label.split("_")[1])

    category_id = le_second.inverse_transform([index])[0]
    emotion = le_first.inverse_transform([category_id])[0]

    #return both the emotion string and the raw model index for KG lookup
    return emotion, str(index)

def get_recommendations(df, sentiment):
    df_sorted = df[df["emotion"] == sentiment]

    if df_sorted.empty:
        return []

    top_by_sent = df_sorted.sort_values(by="Similarity Score 1", ascending=False)
    top_n = min(20, len(df_sorted))
    res = top_by_sent.head(top_n)
    sample = res.sample(n=min(5, len(res)))

    return (sample['Artist(s)'] + " - " + sample['song']).astype(str).tolist()

def analyze_and_recommend():
    text = input_box.get("1.0", tk.END).strip()

    if not text:
        messagebox.showwarning("Error", "Please enter some text.")
        return

    try:
        emotion, sentiment_index = predict_emotion(text)
        emotion_label.config(text=f"Predicted Emotion: {emotion}")
        output_box.delete(0, tk.END)

        results = []

        #use kg if loaded, query directly by predicted sentiment
        if kg is not None:
            results = get_recommendations_by_sentiment(kg, sentiment_index, top_n=5)

        #fall back to csv if kg not available or returns nothing
        if not results:
            results = get_recommendations(df_recommendation, emotion)

        if not results:
            output_box.insert(tk.END, "No recommendations found.")
        else:
            for song in results:
                output_box.insert(tk.END, song)

    except Exception as e:
        messagebox.showerror("Error", str(e))

#GUI
root = tk.Tk()
root.title("Prototype")
root.geometry("600x500")

title = tk.Label(root, text="Insert Lyrics", font=("Arial", 14))
title.pack(pady=10)

input_box = tk.Text(root, height=8, width=60)
input_box.pack(pady=5)

analyze_btn = tk.Button(root, text="Submit", command=analyze_and_recommend)
analyze_btn.pack(pady=10)

emotion_label = tk.Label(root, text="Predicted Emotion: ", font=("Arial", 12))
emotion_label.pack(pady=5)

output_box = tk.Listbox(root, width=70, height=15)
output_box.pack(pady=10)

root.mainloop()
