import pandas as pd


df = pd.read_csv(r"C:\Users\Alex\Desktop\Project 2-2.Prototype\spotify_dataset.csv")
df_cleaned= pd.read_csv(r"C:\Users\Alex\Desktop\Project 2-2. Prototype\cleaned_dataset_spotify.csv")
df_stratified = pd.read_csv(r"C:\Users\Alex\Desktop\Project 2-2. Prototype\stratified_sample_of_song_labels.csv")

all_emotions = df['emotion'].value_counts()
print(all_emotions)
all_labels = df_cleaned['label'].value_counts()
all_stratified_emotions = df_stratified['label'].value_counts()
#print(all_stratified_emotions)
num_labels = len(all_labels)
num_emotions = len(all_emotions)
num_stratified_emotions = len(all_stratified_emotions)
print(num_labels)