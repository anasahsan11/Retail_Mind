
# Day 17: TTS Voice and Multimodal Product Search

import os
import numpy as np
import pandas as pd
import torch

from PIL import Image
from scipy.io.wavfile import write

from transformers import (
    CLIPModel,
    CLIPProcessor,
    VitsModel,
    VitsTokenizer
)


# --------------------------------------------------
# 1. Project paths and model configuration
# --------------------------------------------------

DATA_PATH = "data/fashion-product-images-small"
IMAGE_PATH = os.path.join(DATA_PATH, "image1")
CSV_PATH = os.path.join(DATA_PATH, "styles.csv")

OUTPUT_PATH = "output"
os.makedirs(OUTPUT_PATH, exist_ok=True)

EMBEDDING_FILE = os.path.join(
    OUTPUT_PATH, "day17_catalog_embeddings.npz"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
TTS_MODEL_NAME = "facebook/mms-tts-eng"

print("Using device:", DEVICE)


# --------------------------------------------------
# 2. Load CLIP model and processor
# --------------------------------------------------

print("\nLoading CLIP model...")

clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
clip_model.to(DEVICE)
clip_model.eval()


# --------------------------------------------------
# 3. Load product catalog
# --------------------------------------------------

# Read product information from the Fashion dataset.
products = pd.read_csv(
    CSV_PATH,
    engine="python",
    on_bad_lines="warn"
)

# Keep only the columns required for search.
products = products[
    ["id", "productDisplayName", "articleType", "usage", "season"]
].dropna(subset=["id", "productDisplayName"])

# Convert product IDs to strings for image file matching.
products["id"] = products["id"].astype(int).astype(str)

print("Products loaded:", len(products))


# --------------------------------------------------
# 4. Generate image and text embeddings
# --------------------------------------------------

def generate_catalog_embeddings():

    image_embeddings = []
    text_embeddings = []
    valid_products = []

    # Process products in small batches to control memory usage.
    batch_size = 32

    for start in range(0, len(products), batch_size):

        batch = products.iloc[start:start + batch_size]

        batch_images = []
        batch_texts = []
        batch_products = []

        for _, product in batch.iterrows():

            image_file = os.path.join(
                IMAGE_PATH, product["id"] + ".jpg"
            )

            # Skip products whose images are unavailable.
            if not os.path.exists(image_file):
                continue

            try:
                image = Image.open(image_file).convert("RGB")

                # Build a text description from product metadata.
                description = (
                    f"{product['productDisplayName']}, "
                    f"{product['articleType']}, "
                    f"{product['usage']}, "
                    f"{product['season']}"
                )

                batch_images.append(image)
                batch_texts.append(description)
                batch_products.append(product)

            except Exception as error:
                print("Skipping image:", image_file, error)

        if not batch_images:
            continue

        # Convert images and descriptions into CLIP inputs.
        image_inputs = clip_processor(
            images=batch_images,
            return_tensors="pt"
        ).to(DEVICE)

        text_inputs = clip_processor(
            text=batch_texts,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.inference_mode():

            # Generate image embeddings.
            image_features = clip_model.get_image_features(
                pixel_values=image_inputs["pixel_values"]
            )

            # Generate text embeddings.
            text_features = clip_model.get_text_features(
                input_ids=text_inputs["input_ids"],
                attention_mask=text_inputs["attention_mask"]
            )

            # Normalize vectors for cosine similarity.
            image_features = torch.nn.functional.normalize(
                image_features, dim=1
            )

            text_features = torch.nn.functional.normalize(
                text_features, dim=1
            )

        image_embeddings.extend(image_features.cpu().numpy())
        text_embeddings.extend(text_features.cpu().numpy())
        valid_products.extend(batch_products)

        print(
            "Processed:",
            min(start + batch_size, len(products)),
            "/",
            len(products)
        )

    # Save both embedding types and matching product information.
    valid_products = pd.DataFrame(valid_products)

    np.savez_compressed(
        EMBEDDING_FILE,
        image_embeddings=np.array(image_embeddings),
        text_embeddings=np.array(text_embeddings),
        product_ids=valid_products["id"].to_numpy(),
        product_names=valid_products["productDisplayName"].to_numpy(),
        article_types=valid_products["articleType"].to_numpy(),
        usages=valid_products["usage"].to_numpy(),
        seasons=valid_products["season"].to_numpy()
    )

    print("\nCatalog embeddings saved:", EMBEDDING_FILE)


# --------------------------------------------------
# 5. Load or generate catalog embeddings
# --------------------------------------------------

if not os.path.exists(EMBEDDING_FILE):
    print("\nGenerating catalog embeddings...")
    generate_catalog_embeddings()

catalog = np.load(EMBEDDING_FILE)

image_embeddings = catalog["image_embeddings"]
text_embeddings = catalog["text_embeddings"]


# --------------------------------------------------
# 6. Search products using a text description
# --------------------------------------------------

def search_by_text(query, top_k=5):

    # Convert the search query into a CLIP text embedding.
    inputs = clip_processor(
        text=[query],
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(DEVICE)

    with torch.inference_mode():
        query_embedding = clip_model.get_text_features(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        query_embedding = torch.nn.functional.normalize(
            query_embedding, dim=1
        )

    # Compare text query against catalog image embeddings.
    scores = (
        query_embedding.cpu().numpy() @ image_embeddings.T
    )[0]

    # Find products with the highest similarity.
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = pd.DataFrame({
        "Product ID": catalog["product_ids"][top_indices],
        "Product Name": catalog["product_names"][top_indices],
        "Article Type": catalog["article_types"][top_indices],
        "Similarity": scores[top_indices]
    })

    return results


# --------------------------------------------------
# 7. Search products using an image
# --------------------------------------------------

def search_by_image(image_file, top_k=5):

    # Load the input image.
    image = Image.open(image_file).convert("RGB")

    inputs = clip_processor(
        images=image,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.inference_mode():

        # Convert the query image into an embedding.
        query_embedding = clip_model.get_image_features(
            pixel_values=inputs["pixel_values"]
        )

        query_embedding = torch.nn.functional.normalize(
            query_embedding, dim=1
        )

    # Compare image query against catalog text embeddings.
    scores = (
        query_embedding.cpu().numpy() @ text_embeddings.T
    )[0]

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = pd.DataFrame({
        "Product ID": catalog["product_ids"][top_indices],
        "Product Name": catalog["product_names"][top_indices],
        "Article Type": catalog["article_types"][top_indices],
        "Similarity": scores[top_indices]
    })

    return results


# --------------------------------------------------
# 8. Convert assistant support reply into speech
# --------------------------------------------------

print("\nLoading TTS model...")

tts_tokenizer = VitsTokenizer.from_pretrained(TTS_MODEL_NAME)
tts_model = VitsModel.from_pretrained(TTS_MODEL_NAME)
tts_model.to(DEVICE)
tts_model.eval()


def speak_reply(reply):

    # Convert support reply text into model tokens.
    inputs = tts_tokenizer(
        text=reply,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.inference_mode():

        # Generate the speech waveform.
        waveform = tts_model(**inputs).waveform[0]

    # Save generated speech as a WAV file.
    audio = waveform.cpu().numpy().astype(np.float32)

    audio_file = os.path.join(
        OUTPUT_PATH, "day17_support_reply.wav"
    )

    write(
        audio_file,
        tts_model.config.sampling_rate,
        audio
    )

    print("\nSpeech saved:", audio_file)


# --------------------------------------------------
# 9. Run text search, image search and voice reply
# --------------------------------------------------

if __name__ == "__main__":

    print("\n========== TEXT SEARCH ==========")

    text_query = input(
        "Enter a product description (example: blue casual shirt): "
    )

    text_results = search_by_text(text_query)

    print("\nText search results:")
    print(text_results.to_string(index=False))

    text_results.to_csv(
        os.path.join(OUTPUT_PATH, "day17_text_search_results.csv"),
        index=False
    )

    print("\n========== IMAGE SEARCH ==========")

    image_query = input(
        "Enter an image path (press Enter to skip): "
    )

    if image_query.strip() and os.path.exists(image_query):

        image_results = search_by_image(image_query)

        print("\nImage search results:")
        print(image_results.to_string(index=False))

        image_results.to_csv(
            os.path.join(OUTPUT_PATH, "day17_image_search_results.csv"),
            index=False
        )

    # Sample support reply.
    # In the assistant integration, pass the actual LLM reply here.
    support_reply = (
        "Your order is being processed. "
        "Thank you for shopping with us."
    )

    speak_reply(support_reply)

    print("\nDay 17 completed successfully!")