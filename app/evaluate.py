import json
import os
import numpy as np
import tensorflow as tf
from tqdm import tqdm
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from app.caption import generate_caption, load_model_and_tokenizer
from app.utils import MAX_LENGTH

# === Config ===
ANNOTATION_FILE = "D:/Image Captioning/coco2017 datasets/annotations/captions_val2017.json"
IMAGE_FOLDER = "D:/Image Captioning/coco2017 datasets/val2017"
NUM_IMAGES = 50  # change this to 1000 or more for full eval

# === Load Annotations ===
with open(ANNOTATION_FILE, 'r') as f:
    coco_data = json.load(f)

# === Build Image-Caption Mapping ===
image_id_to_file = {img['id']: img['file_name'] for img in coco_data['images']}
annotations = coco_data['annotations']

image_captions = {}
for ann in annotations:
    img_id = ann['image_id']
    caption = ann['caption'].strip().lower()
    image_captions.setdefault(img_id, []).append(caption)

# === Evaluation Lists ===
generated = []
references = []

# === Load Model and Tokenizer Once ===
load_model_and_tokenizer()

print(f"\nGenerating captions for {NUM_IMAGES} images...\n")

# === Generate and Evaluate ===
count = 0
for img_id, ref_caps in tqdm(image_captions.items()):
    if count >= NUM_IMAGES:
        break
    file_name = image_id_to_file.get(img_id)
    image_path = os.path.join(IMAGE_FOLDER, file_name)
    if not os.path.exists(image_path):
        continue
    try:
        pred_caption = generate_caption(image_path).lower().strip()
    except Exception as e:
        print(f"Error with image {file_name}: {e}")
        continue

    references.append(ref_caps)
    generated.append(pred_caption)
    count += 1

# === Compute BLEU and METEOR ===
smoothie = SmoothingFunction().method4
bleu_scores = []
meteor_scores = []

for refs, hyp in zip(references, generated):
    hyp_tokens = hyp.split()
    refs_tokens = [ref.split() for ref in refs]

    bleu = sentence_bleu(refs_tokens, hyp_tokens, smoothing_function=smoothie)
    meteor = meteor_score([ref.split() for ref in refs], hyp.split())
    
    bleu_scores.append(bleu)
    meteor_scores.append(meteor)

avg_bleu = np.mean(bleu_scores)
avg_meteor = np.mean(meteor_scores)

# === Print Results ===
print("\n=== Evaluation Results ===")
print(f"BLEU Score: {avg_bleu:.4f}")
print(f"METEOR Score: {avg_meteor:.4f}")
