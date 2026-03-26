import pandas as pd 

df = pd.read_csv(r"C:\Users\Alex\Desktop\Project 2-2.Prototype\spotify_dataset.csv")

def get_recommendations(df, sentiment):
    df_sorted = df[df["emotion"] == sentiment]
    top_by_sent = df_sorted.sort_values(by="Similarity Score 1", ascending=False)
    top_n = min(20, len(df_sorted))
    res = top_by_sent.head(top_n)
    sample = res.sample(n=5)
    return (sample['Artist(s)']+ " - " + sample['song']).astype(str).tolist()

rec = get_recommendations(df, "sadness")
for song in rec:
    print(song)
