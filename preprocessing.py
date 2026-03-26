import pandas as pd
from sklearn.preprocessing import LabelEncoder
import pickle

def clean_and_preprocess(df):
    df['cleaned'] = df['text'].astype(str).str.lower()
    df['cleaned'] = df['cleaned'].str.replace(r'[\n\t\r]', ' ', regex=True)
    df['cleaned'] = df['cleaned'].str.strip()
    df['cleaned'] = df['cleaned'].str.replace(r'\s+', ' ', regex=True)
    
    return df[['text', 'cleaned', 'label']]


def create_stratified_sample(df):
    main_labels = []
    count_main_labels = df['label'].value_counts().to_dict()
    for label, count in count_main_labels.items():
        if count > 1000:
            main_labels.append(label)
    df = df[df['label'].isin(main_labels)].copy()

    to_stratify = 50000/len(df)

    df_sample = df.groupby('label').sample(frac=to_stratify,random_state=42)

    label = LabelEncoder()
    df_sample['label'] = label.fit_transform(df_sample['label'])

    with open('label_encoder_after_proprocessing.pkl', "wb") as f:
        pickle.dump(label, f)
    return df_sample


df = pd.read_csv(r"C:\Users\Alex\Desktop\Project 2-2.Prototype\spotify_dataset.csv")
df = df.drop_duplicates(subset=['text']).copy()
df2 = pd.read_csv(r"C:\Users\Alex\Desktop\Project 2-2. Prototype\cleaned_dataset_spotify.csv")


label = LabelEncoder()
df['label'] = label.fit_transform(df['emotion'])

with open('label_encoder.pkl', "wb") as f:
    pickle.dump(label, f)

print(df.head())
#cleaned_df = clean_and_preprocess(df)
#cleaned_df.to_csv("cleaned_dataset_spotify.csv", index=False)
stratified_sample = create_stratified_sample(df2)
stratified_sample.to_csv("stratified_sample_of_song_labels.csv", index=False)
print("Stratified sample created. Success !")





