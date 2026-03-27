from transformers import pipeline
import pickle
import pandas as pd
from recommendations import get_recommendations


classifier = pipeline("text-classification", model="./spotify_model_final", device=0)

text = "How can you see into my eyes like open doors? Leading you down into my core Where I've become so numb Without a soul My spirit's sleeping somewhere cold Until you find it there and lead it back home Wake me up inside (save me) Call my name and save me from the dark (wake me up) Bid my blood to run (I can't wake up) Before I come undone (save me) Save me from the nothing I've become Now that I know what I'm without You can't just leave me Breathe into me and make me real Bring (bring) me (me) to life Wake me up inside (save me) Call my name and save me from the dark (wake me up) Bid my blood to run (I can't wake up) Before I come undone (save me) Save me from the nothing I've become Bring me to life I've been living a lie There's nothing inside Bring me to life Frozen (frozen) inside without your touch Without your love, darling Only (only) you are the life among the dead All of this time, I can't believe I couldn't see Kept in the dark, but you were there in front of me I've been sleeping a thousand years, it seems Got to open my eyes to everything Without a thought, without a voice, without a soul Don't let me die here (There must be something more) bring me to life Wake me up inside (save me) Call my name and save me from the dark (wake me up) Bid my blood to run (I can't wake up) Before I come undone (save me) Save me from the nothing I've become Bring me to life I've been living a lie There's nothing inside Bring me to life"

with open('label_encoder_after_proprocessing.pkl', 'rb') as f:
    le_second = pickle.load(f) 

with open('label_encoder.pkl', 'rb') as f:
    le_first = pickle.load(f) 

df = pd.read_csv(r"spotify_dataset.csv")

result = classifier(text)
label = result[0]['label']
label_id = int(label.split('_')[1])
category_id = le_second.inverse_transform([label_id])[0]
emotion = le_first.inverse_transform([category_id])[0]
print()
print(f"Input text:\n{text}")
print(f"\nEmotion classified: {emotion}. Model's confidence is {result[0]['score']}\n")
print("Personal recommendation(based on sentiment): \n")
res = get_recommendations(df, emotion)
for song in res:
    print(song)
