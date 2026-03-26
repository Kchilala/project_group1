from transformers import pipeline
import pickle


classifier = pipeline("text-classification", model="./spotify_model_final", device=0)

text = "How can you see into my eyes like open doors? Leading you down into my core Where I've become so numb Without a soul My spirit's sleeping somewhere cold Until you find it there and lead it back home Wake me up inside (save me) Call my name and save me from the dark (wake me up) Bid my blood to run (I can't wake up) Before I come undone (save me) Save me from the nothing I've become Now that I know what I'm without You can't just leave me Breathe into me and make me real Bring (bring) me (me) to life Wake me up inside (save me) Call my name and save me from the dark (wake me up) Bid my blood to run (I can't wake up) Before I come undone (save me) Save me from the nothing I've become Bring me to life I've been living a lie There's nothing inside Bring me to life Frozen (frozen) inside without your touch Without your love, darling Only (only) you are the life among the dead All of this time, I can't believe I couldn't see Kept in the dark, but you were there in front of me I've been sleeping a thousand years, it seems Got to open my eyes to everything Without a thought, without a voice, without a soul Don't let me die here (There must be something more) bring me to life Wake me up inside (save me) Call my name and save me from the dark (wake me up) Bid my blood to run (I can't wake up) Before I come undone (save me) Save me from the nothing I've become Bring me to life I've been living a lie There's nothing inside Bring me to life"

with open('label_encoder_after_proprocessing.pkl', 'rb') as f:
    le_second = pickle.load(f) 

with open('label_encoder.pkl', 'rb') as f:
    le_first = pickle.load(f) 

print(f"{'Model shows':<15} | {'ID in database':<10} | {'Emotion'}")
print("-" * 50)

#Decoding labels
for i in range(len(le_second.classes_)):
    label_name = f"LABEL_{i}"
    category_id = le_second.inverse_transform([i])[0]
    original_emotion = le_first.inverse_transform([category_id])[0]
    
    print(f"{label_name:<15} | {category_id:<10} | {original_emotion}")
result = classifier(text, truncation=True, max_length=512)

print(f"Text: {text}")
print(f"Result: {result}")