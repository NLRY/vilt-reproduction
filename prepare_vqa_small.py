"""
VQAv2 Small-Scale PoC: 500 train + 200 val, direct COCO URL download.
Each image ~100KB, total download ~70MB over proxy — takes ~5 min.

Usage:
  python prepare_vqa_small.py                     # uses default paths
  python prepare_vqa_small.py --data_dir ./data   # custom data dir
"""
import json, os, sys, random, requests, time, argparse
from collections import Counter
from PIL import Image
from io import BytesIO
from tqdm import tqdm

# Default paths — override with --data_dir
_DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vqav2")

def get_paths():
    p = argparse.ArgumentParser(description="Prepare VQAv2 small-scale dataset")
    p.add_argument("--data_dir", type=str, default=_DEFAULT_DATA_DIR, help="Data directory")
    args = p.parse_args()
    data_dir = args.data_dir
    os.makedirs(data_dir, exist_ok=True)
    image_dir = os.path.join(data_dir, "images")
    os.makedirs(image_dir, exist_ok=True)
    return data_dir, image_dir

DATA_DIR, IMAGE_DIR = get_paths()
TRAIN_Q = os.path.join(DATA_DIR, "v2_OpenEnded_mscoco_train2014_questions.json")
TRAIN_A = os.path.join(DATA_DIR, "v2_mscoco_train2014_annotations.json")
VAL_Q = os.path.join(DATA_DIR, "v2_OpenEnded_mscoco_val2014_questions.json")
VAL_A = os.path.join(DATA_DIR, "v2_mscoco_val2014_annotations.json")

N_TRAIN, N_VAL, TOP_K = 500, 200, 50  # smaller vocab for small dataset
COCO_URL = "http://images.cocodataset.org/{split}2014/COCO_{split}2014_{img_id:012d}.jpg"
os.makedirs(IMAGE_DIR, exist_ok=True)
random.seed(42)

# --- Load ---
print("Loading VQAv2 annotations...")
with open(TRAIN_Q) as f: train_q = json.load(f)["questions"]
with open(TRAIN_A) as f: train_a = json.load(f)["annotations"]
with open(VAL_Q) as f: val_q = json.load(f)["questions"]
with open(VAL_A) as f: val_a = json.load(f)["annotations"]

def merge(qs, anns):
    qd = {q["question_id"]: q for q in qs}
    return [{"question_id": a["question_id"], "image_id": a["image_id"],
             "question": qd[a["question_id"]]["question"],
             "answer": a["multiple_choice_answer"]}
            for a in anns if a["question_id"] in qd]

train_data = merge(train_q, train_a)
val_data = merge(val_q, val_a)
print(f"  Train: {len(train_data)}, Val: {len(val_data)}")

# --- Build vocab ---
counter = Counter(d["answer"] for d in train_data)
top_answers = [a for a, _ in counter.most_common(TOP_K)]
ans2id = {a: i for i, a in enumerate(top_answers)}
id2ans = {i: a for i, a in enumerate(top_answers)}
print(f"  Top-{TOP_K} answers, e.g.: {top_answers[:5]}")

# --- Filter + Sample ---
ans_set = set(ans2id.keys())
train_f = [d for d in train_data if d["answer"] in ans_set]
val_f = [d for d in val_data if d["answer"] in ans_set]
train_sub = random.sample(train_f, min(N_TRAIN, len(train_f)))
val_sub = random.sample(val_f, min(N_VAL, len(val_f)))
print(f"  Sampled: train={len(train_sub)}, val={len(val_sub)}")

# --- Download images ---
all_samples = train_sub + val_sub
needed_ids = set(s["image_id"] for s in all_samples)
print(f"\nDownloading {len(needed_ids)} unique images (~{len(needed_ids)*80/1024:.0f} MB)...")

ok, fail = 0, 0
for img_id in tqdm(needed_ids, desc="Downloading"):
    for split in ["train", "val"]:
        path = os.path.join(IMAGE_DIR, f"COCO_{split}2014_{img_id:012d}.jpg")
        if os.path.exists(path):
            ok += 1; break
        url = COCO_URL.format(split=split, img_id=img_id)
        try:
            r = requests.get(url, timeout=10)
            if r.status_code == 200:
                Image.open(BytesIO(r.content)).convert("RGB").save(path)
                ok += 1; break
        except: continue
    else:
        fail += 1

print(f"  Downloaded: {ok}, Failed: {fail}")

# --- Save ---
def save_jsonl(data, path):
    with open(path, "w", encoding="utf-8") as f:
        for d in data: f.write(json.dumps(d, ensure_ascii=False) + "\n")

save_jsonl(train_sub, os.path.join(DATA_DIR, "train_subset.jsonl"))
save_jsonl(val_sub, os.path.join(DATA_DIR, "val_subset.jsonl"))
with open(os.path.join(DATA_DIR, "answer_vocab.json"), "w") as f:
    json.dump({"ans2id": ans2id, "id2ans": id2ans}, f, ensure_ascii=False)

total = len([f for f in os.listdir(IMAGE_DIR) if f.endswith('.jpg')])
size_mb = sum(os.path.getsize(os.path.join(IMAGE_DIR, f)) for f in os.listdir(IMAGE_DIR) if f.endswith('.jpg')) / 1e6
print(f"\nDone! {total} images ({size_mb:.1f} MB), {len(train_sub)} train + {len(val_sub)} val samples")
