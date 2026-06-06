"""
VQAv2 Full Dataset Preparation (images already extracted)
Creates: train_subset.jsonl, val_subset.jsonl, answer_vocab.json

Usage:
  python prepare_vqa_full.py                     # uses default paths
  python prepare_vqa_full.py --data_dir ./data   # custom data dir
"""
import json
import os
import sys
import random
import argparse
from collections import Counter

# Default paths — override with --data_dir
_DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vqav2")

p = argparse.ArgumentParser(description="Prepare VQAv2 full dataset")
p.add_argument("--data_dir", type=str, default=_DEFAULT_DATA_DIR, help="Data directory")
args = p.parse_args()

DATA_DIR = args.data_dir
IMAGE_DIR = os.path.join(DATA_DIR, "images")

NUM_TRAIN = 15000
NUM_VAL = 3000
TOP_K_ANSWERS = 100

random.seed(42)

# --- 1. Load annotations ---
print("=" * 60)
print("Step 1: Loading VQAv2 annotations...")

with open(os.path.join(DATA_DIR, "v2_OpenEnded_mscoco_train2014_questions.json")) as f:
    train_q = json.load(f)["questions"]
with open(os.path.join(DATA_DIR, "v2_mscoco_train2014_annotations.json")) as f:
    train_a = json.load(f)["annotations"]
with open(os.path.join(DATA_DIR, "v2_OpenEnded_mscoco_val2014_questions.json")) as f:
    val_q = json.load(f)["questions"]
with open(os.path.join(DATA_DIR, "v2_mscoco_val2014_annotations.json")) as f:
    val_a = json.load(f)["annotations"]

def merge(q_list, a_list):
    qd = {q["question_id"]: q for q in q_list}
    return [{
        "question_id": a["question_id"],
        "image_id": a["image_id"],
        "question": qd[a["question_id"]]["question"],
        "answer": a["multiple_choice_answer"],
    } for a in a_list if a["question_id"] in qd]

train_data = merge(train_q, train_a)
val_data = merge(val_q, val_a)
print(f"  Train samples: {len(train_data)}")
print(f"  Val samples: {len(val_data)}")

# --- 2. Build answer vocabulary ---
print(f"\nStep 2: Building top-{TOP_K_ANSWERS} answer vocabulary...")
counter = Counter(d["answer"] for d in train_data)
top_answers = [ans for ans, _ in counter.most_common(TOP_K_ANSWERS)]
ans2id = {ans: i for i, ans in enumerate(top_answers)}
id2ans = {i: ans for i, ans in enumerate(top_answers)}
print(f"  Top answers: {top_answers[:10]}...")

# --- 3. Filter and sample ---
print(f"\nStep 3: Filtering & sampling...")
ans_set = set(ans2id.keys())
train_f = [s for s in train_data if s["answer"] in ans_set]
val_f = [s for s in val_data if s["answer"] in ans_set]
print(f"  After filtering to top-{TOP_K_ANSWERS}: train={len(train_f)}, val={len(val_f)}")

train_sub = random.sample(train_f, min(NUM_TRAIN, len(train_f)))
val_sub = random.sample(val_f, min(NUM_VAL, len(val_f)))
print(f"  Sampled: train={len(train_sub)}, val={len(val_sub)}")

# --- 4. Verify images exist ---
print(f"\nStep 4: Verifying images...")
all_samples = train_sub + val_sub
missing = 0
for s in all_samples:
    img_id = s["image_id"]
    # COCO naming: COCO_{split}2014_{id:012d}.jpg
    found = False
    for split in ["train", "val"]:
        path = os.path.join(IMAGE_DIR, f"COCO_{split}2014_{img_id:012d}.jpg")
        if os.path.exists(path):
            found = True
            break
    if not found:
        missing += 1
        if missing <= 5:
            print(f"  [MISSING] image_id={img_id}")

print(f"  Missing images: {missing}/{len(all_samples)}")
if missing > len(all_samples) * 0.1:
    print(f"  WARNING: {missing} images missing, may affect training!")

# --- 5. Save ---
print(f"\nStep 5: Saving dataset files...")

def save_jsonl(data, path):
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

# Save full dataset files
save_jsonl(train_sub, os.path.join(DATA_DIR, "train_subset.jsonl"))
save_jsonl(val_sub, os.path.join(DATA_DIR, "val_subset.jsonl"))
with open(os.path.join(DATA_DIR, "answer_vocab.json"), "w") as f:
    json.dump({"ans2id": ans2id, "id2ans": id2ans}, f, ensure_ascii=False)

# Stats
total_imgs = len([f for f in os.listdir(IMAGE_DIR) if f.endswith(".jpg")])
total_gb = sum(
    os.path.getsize(os.path.join(IMAGE_DIR, f))
    for f in os.listdir(IMAGE_DIR) if f.endswith(".jpg")
) / 1e9
print(f"\n{'='*60}")
print(f"Full dataset ready!")
print(f"  Images available: {total_imgs} ({total_gb:.1f} GB)")
print(f"  Train samples: {len(train_sub)}")
print(f"  Val samples: {len(val_sub)}")
print(f"  Answer classes: {TOP_K_ANSWERS}")
print(f"  Files: train_subset.jsonl, val_subset.jsonl, answer_vocab.json")
print(f"{'='*60}")
