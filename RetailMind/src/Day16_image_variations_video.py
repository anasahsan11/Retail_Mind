
import os
import torch
import pandas as pd
import cv2

from PIL import Image, ImageOps
from diffusers import StableDiffusionImg2ImgPipeline


# -------------------- PATHS --------------------

DATA_PATH = "data/fashion-product-images-small/styles.csv"
IMAGE_FOLDER = "data/fashion-product-images-small/images1"

MODEL_PATH = "models/day15_stable_diffusion"

OUTPUT_PATH = "output/day16_variations"
VIDEO_PATH = "output/day16_promo_video.mp4"

PRODUCT_ID = 15970
SEED = 42

# Experiment with different image strength and guidance values
STRENGTH_VALUES = [0.35, 0.55, 0.75]
GUIDANCE_VALUES = [6.5, 7.5]


os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs("output", exist_ok=True)


# -------------------- CHECK GPU --------------------

if not torch.cuda.is_available():
    raise RuntimeError("Please use a GPU runtime in Google Colab.")


# -------------------- LOAD PRODUCT DATA --------------------

df = pd.read_csv(
    DATA_PATH,
    engine="python",
    on_bad_lines="warn"
)

product = df[df["id"] == PRODUCT_ID]

if product.empty:
    raise ValueError("Product ID not found.")

product = product.iloc[0]

# Get original product image
image_path = os.path.join(IMAGE_FOLDER, f"{PRODUCT_ID}.jpg")

if not os.path.exists(image_path):
    raise FileNotFoundError(f"Product image not found: {image_path}")

# Resize image to 512x512 while preserving its proportions
original_image = Image.open(image_path).convert("RGB")
original_image = ImageOps.pad(original_image, (512, 512))

print("Product:", product["productDisplayName"])


# -------------------- LOAD IMG2IMG MODEL --------------------

print("\nLoading Stable Diffusion img2img model...")

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16
)

pipe = pipe.to("cuda")

print("Model loaded successfully!")


# -------------------- CREATE PROMPT --------------------

prompt = (
    f"Professional commercial product photograph of "
    f"{product['productDisplayName']}, "
    f"{product['articleType']}, "
    f"{product['usage']} style, "
    f"{product['season']} collection, "
    "premium fashion advertising, studio lighting, "
    "clean background, realistic details"
)

negative_prompt = (
    "blurry, low quality, distorted, deformed, "
    "watermark, text, unrealistic product"
)


# -------------------- GENERATE IMAGE VARIATIONS --------------------

results = []
video_frames = [original_image]

for strength in STRENGTH_VALUES:

    for guidance in GUIDANCE_VALUES:

        print(
            f"\nGenerating variation: "
            f"strength={strength}, guidance={guidance}"
        )

        # Fixed seed for reproducible generation
        generator = torch.Generator("cuda").manual_seed(SEED)

        image = pipe(
            prompt=prompt,
            image=original_image,
            strength=strength,
            guidance_scale=guidance,
            negative_prompt=negative_prompt,
            num_inference_steps=30,
            generator=generator
        ).images[0]

        # Save generated variation
        filename = (
            f"variation_s{strength}_g{guidance}.png"
        )

        save_path = os.path.join(OUTPUT_PATH, filename)
        image.save(save_path)

        video_frames.append(image)

        results.append({
            "Product_ID": PRODUCT_ID,
            "Product_Name": product["productDisplayName"],
            "Strength": strength,
            "Guidance_Scale": guidance,
            "Seed": SEED,
            "Image": filename
        })

        print("Saved:", save_path)


# -------------------- SAVE EXPERIMENT RESULTS --------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "output/day16_variation_results.csv",
    index=False
)


# -------------------- CREATE PROMO VIDEO --------------------

# Assemble original image and generated variations into an MP4
height, width = 512, 512

video = cv2.VideoWriter(
    VIDEO_PATH,
    cv2.VideoWriter_fourcc(*"mp4v"),
    2,
    (width, height)
)

for frame in video_frames:

    frame = frame.resize((width, height))

    # Convert RGB image to OpenCV BGR format
    frame = cv2.cvtColor(
        __import__("numpy").array(frame),
        cv2.COLOR_RGB2BGR
    )

    # Display each image for approximately 2 seconds
    for _ in range(4):
        video.write(frame)

video.release()


# -------------------- COMPLETED --------------------

print("\nDay 16 completed successfully!")
print("Generated variations:", OUTPUT_PATH)
print("Experiment results: output/day16_variation_results.csv")
print("Promo video:", VIDEO_PATH)
