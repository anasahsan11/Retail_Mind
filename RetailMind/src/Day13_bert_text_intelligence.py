
import os
import pandas as pd
import torch
import joblib

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# -------------------- SETTINGS --------------------

DATA_PATH = "data/Reviews.csv"
BASELINE_PATH = "models/day12_sentiment_pipeline.joblib"

SENTIMENT_MODEL_PATH = "models/day13_bert_sentiment"
TICKET_MODEL_PATH = "models/day13_bert_ticket_routing"

os.makedirs("models", exist_ok=True)
os.makedirs("output", exist_ok=True)

MODEL_NAME = "bert-base-uncased"

# Small settings for CPU-only training
MAX_LENGTH = 64
BATCH_SIZE = 4
EPOCHS = 1
SAMPLES_PER_CLASS = 200

device = torch.device("cpu")

print("Running on CPU. Small training mode enabled.")


# -------------------- LOAD DATA --------------------

df = pd.read_csv(DATA_PATH)

# Support the Day 12 dataset formats
if "Text" in df.columns and "Score" in df.columns:
    df = df[["Text", "Score"]].dropna()
    df["label"] = df["Score"].map({
        1: 0, 2: 0,
        4: 1, 5: 1
    })
    df = df.dropna(subset=["label"])

elif "content" in df.columns and "label" in df.columns:
    df = df[["content", "label"]].dropna()
    df.columns = ["text", "label"]

else:
    raise ValueError("Reviews.csv must contain Text/Score or content/label columns.")

if "Text" in df.columns:
    df = df.rename(columns={"Text": "text"})

df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""]
df["label"] = df["label"].astype(int)

# Keep only positive and negative sentiment labels
df = df[df["label"].isin([0, 1])].reset_index(drop=True)

# Keep a maximum of 200 reviews per sentiment class
# Keep a maximum of 200 reviews per sentiment class
df = pd.concat([
    group.sample(
        n=min(len(group), SAMPLES_PER_CLASS),
        random_state=42
    )
    for _, group in df.groupby("label")
]).reset_index(drop=True)

print("Training dataset size:", len(df))

# Same text-cleaning function used in Day 12
nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))
tokenizer = RegexpTokenizer(r"[a-z]+")


def clean_text(text):
    tokens = tokenizer.tokenize(str(text).lower())
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

# -------------------- TICKET CATEGORIES --------------------

# Assign support-ticket categories using review keywords
def get_ticket_category(text):
    text = text.lower()

    if any(word in text for word in ["delivery", "shipping", "arrived", "shipment"]):
        return "Delivery"

    if any(word in text for word in ["refund", "payment", "charged", "money"]):
        return "Refund_Payment"

    if any(word in text for word in ["broken", "damaged", "defective", "quality"]):
        return "Product_Issue"

    return "General"


df["ticket"] = df["text"].apply(get_ticket_category)


# -------------------- TOKENIZER --------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# Convert text into BERT input tensors
def encode_texts(texts):
    return tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )


class ReviewDataset(Dataset):
    def __init__(self, texts, labels):
        self.inputs = encode_texts(texts)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "input_ids": self.inputs["input_ids"][index],
            "attention_mask": self.inputs["attention_mask"][index],
            "labels": self.labels[index]
        }


# -------------------- TRAIN AND EVALUATE --------------------

def train_model(model, train_loader):

    # Freeze BERT base layers to reduce CPU training
    for parameter in model.base_model.parameters():
        parameter.requires_grad = False

    model.to(device)

    # Train only the classification head
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=2e-5
    )

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for batch in train_loader:
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            optimizer.zero_grad()

            outputs = model(**batch)
            outputs.loss.backward()
            optimizer.step()

            total_loss += outputs.loss.item()

        print(
            f"Epoch {epoch + 1}/{EPOCHS}, "
            f"Loss: {total_loss / len(train_loader):.4f}"
        )

    return model


def evaluate_model(model, test_loader, class_names):

    model.eval()

    correct = 0
    total = 0

    class_correct = [0] * len(class_names)
    class_total = [0] * len(class_names)

    with torch.no_grad():
        for batch in test_loader:

            labels = batch["labels"].to(device)

            inputs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device)
            }

            predictions = model(**inputs).logits.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += len(labels)

            for label, prediction in zip(labels, predictions):
                class_total[label.item()] += 1

                if label == prediction:
                    class_correct[label.item()] += 1

    results = {
        "accuracy": correct / total
    }

    for index, name in enumerate(class_names):
        results[name] = (
            class_correct[index] / class_total[index]
            if class_total[index] else 0
        )

    return results


# -------------------- TRAIN SENTIMENT BERT --------------------

sentiment_texts = df["text"].tolist()
sentiment_labels = df["label"].tolist()

# Create an 80:20 train-test split
generator = torch.Generator().manual_seed(42)
indices = torch.randperm(len(df), generator=generator)

split = int(0.8 * len(df))

train_indices = indices[:split]
test_indices = indices[split:]

train_dataset = ReviewDataset(
    [sentiment_texts[i] for i in train_indices],
    [sentiment_labels[i] for i in train_indices]
)

test_dataset = ReviewDataset(
    [sentiment_texts[i] for i in test_indices],
    [sentiment_labels[i] for i in test_indices]
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE
)

sentiment_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

sentiment_model = train_model(sentiment_model, train_loader)

sentiment_results = evaluate_model(
    sentiment_model,
    test_loader,
    ["Negative", "Positive"]
)

sentiment_model.save_pretrained(SENTIMENT_MODEL_PATH)
tokenizer.save_pretrained(SENTIMENT_MODEL_PATH)


# -------------------- COMPARE WITH DAY 12 --------------------

baseline_model = joblib.load(BASELINE_PATH)

test_texts = [sentiment_texts[i] for i in test_indices]
test_labels = [sentiment_labels[i] for i in test_indices]

# Day 12 TF-IDF + Logistic Regression baseline
baseline_predictions = baseline_model.predict(test_texts)

baseline_accuracy = sum(
    prediction == actual
    for prediction, actual in zip(baseline_predictions, test_labels)
) / len(test_labels)

comparison = pd.DataFrame([
    {"Model": "Day 12 TF-IDF", "Accuracy": baseline_accuracy},
    {"Model": "Day 13 BERT", "Accuracy": sentiment_results["accuracy"]}
])

comparison.to_csv(
    "output/day13_sentiment_comparison.csv",
    index=False
)


# -------------------- TRAIN TICKET ROUTING BERT --------------------

ticket_names = sorted(df["ticket"].unique())

ticket_to_id = {
    name: index
    for index, name in enumerate(ticket_names)
}

ticket_labels = [
    ticket_to_id[name]
    for name in df["ticket"]
]

ticket_train_dataset = ReviewDataset(
    [sentiment_texts[i] for i in train_indices],
    [ticket_labels[i] for i in train_indices]
)

ticket_test_dataset = ReviewDataset(
    [sentiment_texts[i] for i in test_indices],
    [ticket_labels[i] for i in test_indices]
)

ticket_train_loader = DataLoader(
    ticket_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

ticket_test_loader = DataLoader(
    ticket_test_dataset,
    batch_size=BATCH_SIZE
)

# Reuse the sentiment-trained BERT model for ticket routing
ticket_model = AutoModelForSequenceClassification.from_pretrained(
    SENTIMENT_MODEL_PATH,
    num_labels=len(ticket_names),
    ignore_mismatched_sizes=True
)

ticket_model = train_model(ticket_model, ticket_train_loader)

ticket_results = evaluate_model(
    ticket_model,
    ticket_test_loader,
    ticket_names
)

ticket_model.save_pretrained(TICKET_MODEL_PATH)
tokenizer.save_pretrained(TICKET_MODEL_PATH)


# -------------------- SAVE RESULTS --------------------

pd.DataFrame([
    {"Class": name, "Accuracy": ticket_results[name]}
    for name in ticket_names
]).to_csv(
    "output/day13_ticket_classification.csv",
    index=False
)

with open("output/day13_metrics.txt", "w") as file:

    file.write(f"Day 12 TF-IDF Accuracy: {baseline_accuracy:.4f}\n")

    file.write(
        f"Day 13 BERT Sentiment Accuracy: "
        f"{sentiment_results['accuracy']:.4f}\n"
    )

    file.write(
        f"Ticket Routing Accuracy: "
        f"{ticket_results['accuracy']:.4f}\n"
    )

    file.write("\nTicket Class Accuracy:\n")

    for name in ticket_names:
        file.write(f"{name}: {ticket_results[name]:.4f}\n")


print("\nDay 13 BERT training completed.")
print(comparison)
print("\nTicket Results:", ticket_results)
