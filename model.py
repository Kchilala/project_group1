import torch
import pandas as pd
from transformers import AutoModelForSequenceClassification
from transformers import Trainer, TrainingArguments
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split
from datasets import Dataset


def model_training():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv("stratified_sample_of_song_labels.csv")    
    num_classes = df["label"].nunique()
    print(f"The device used: {device}")

    dataset = Dataset.from_pandas(df)
    tokenizer = AutoTokenizer.from_pretrained("FacebookAI/roberta-base")
    def tokenize(ex):
        return tokenizer(ex['cleaned'], truncation=True, padding="max_length", max_length=128)
    print("Tokenization...")
    tokenized_dataset = dataset.map(tokenize, batched=True)
    train_test = tokenized_dataset.train_test_split(test_size=0.1, seed=42)

    model = AutoModelForSequenceClassification.from_pretrained("FacebookAI/roberta-base", num_labels = num_classes).to(device)

    training_args = TrainingArguments(output_dir='./results', num_train_epochs=3, per_device_train_batch_size=16, per_device_eval_batch_size=16, warmup_steps=500,weight_decay=0.01, logging_dir='./logs', logging_steps=100, eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True, fp16=True, report_to="tensorboard")
    
    trainer = Trainer(model=model, args=training_args,train_dataset=train_test['train'], eval_dataset=train_test['test'])
    print("Learning...")
    trainer.train()

    model.save_pretrained("spotify_model_final")
    tokenizer.save_pretrained("spotify_model_final")
    print("Ready! Model is saved in the 'spotify_model_final' folder")


if __name__ == "__main__":
    model_training()