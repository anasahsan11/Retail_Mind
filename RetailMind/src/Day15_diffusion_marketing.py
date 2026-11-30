
import os
import torch
import pandas as pd

from diffusers import StableDiffusionPipeline


# -------------------- PATHS --------------------

DATA_PATH = "data/fashion-product-images-small/styles.csv"
MODEL_PATH = "models/day15_stable_diffusion"
OUTPUT_PATH = "output"

MODEL_NAME = "runwayml/stable-diffusion-v1-5"

SEED = 42
GUIDANCE_SCALE = 7.5


os.makedirs("models", exist_ok=True)
os.makedirs(OUTPUT_PATH, exist_ok=True)


# -------------------- CHECK GPU --------------------

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU not found. Run this script in a GPU-enabled runtime."
    )


# -------------------- LOAD MODEL --------------------

print("Loading Stable Diffusion...")

if os.path.exists(os.path.join(MODEL_PATH, "model_index.json")):
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16
    )
else:
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16
    )

    # Save pretrained model inside models folder
    pipe.save_pretrained(MODEL_PATH)

pipe = pipe.to("cuda")

print("Stable Diffusion loaded!")


# -------------------- LOAD PRODUCT DATA --------------------

df = pd.read_csv(DATA_PATH)

print("\nAvailable products:")
print(df[["id", "productDisplayName"]].head(10))

product_id = int(input("\nEnter Product ID: "))

product = df[df["id"] == product_id]

if product.empty:
    raise ValueError("Product ID not found.")

product = product.iloc[0]


# -------------------- CREATE PROMPT --------------------

category = product["articleType"]
style = product["usage"]
setting = product["season"]
product_name = product["productDisplayName"]

# Prompt template using product metadata
prompt = (
    f"Professional marketing photograph of {product_name}, "
    f"{category}, {style} style, {setting} collection, "
    "premium product photography, attractive composition, "
    "studio lighting, realistic details, commercial advertising"
)

negative_prompt = (
    "blurry, low quality, distorted, deformed, "
    "watermark, text, bad proportions"
)


# -------------------- GENERATE IMAGE --------------------

generator = torch.Generator(device="cuda").manual_seed(SEED)

print("\nGenerating marketing image...")

image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    guidance_scale=GUIDANCE_SCALE,
    num_inference_steps=30,
    generator=generator
).images[0]


# -------------------- SAVE OUTPUT --------------------

image_path = os.path.join(
    OUTPUT_PATH,
    f"day15_product_{product_id}_seed_{SEED}.png"
)

image.save(image_path)

# Save prompt details as a small prompt library
prompt_data = pd.DataFrame([{
    "Product_ID": product_id,
    "Product_Name": product_name,
    "Prompt": prompt,
    "Negative_Prompt": negative_prompt,
    "Seed": SEED,
    "Guidance_Scale": GUIDANCE_SCALE
}])

prompt_path = os.path.join(
    OUTPUT_PATH,
    "day15_prompt_library.csv"
)

if os.path.exists(prompt_path):
    prompt_data.to_csv(prompt_path, mode="a", header=False, index=False)
else:
    prompt_data.to_csv(prompt_path, index=False)

print("\nImage saved:", image_path)
print("Prompt library saved:", prompt_path)
