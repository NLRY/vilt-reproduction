# -*- coding: utf-8 -*-
"""
============================================================================
ViLT NLVR2 Visual Reasoning -- Fully Annotated Implementation
============================================================================
Paper: ViLT: Vision-and-Language Transformer Without Convolution or Region
       Supervision (Kim et al., ICML 2021)

NLVR2 Task:
  - Natural Language Visual Reasoning 2
  - Input: TWO images (left/right) + a natural language statement
  - Output: True (statement holds) or False (statement does not hold)
  - Essence: binary classification over image pairs

ViLT on NLVR2:
  - ViLT-B/32: test-P 76.13 (vs UNITER-base: 75.80)
  - "Pair method": concatenate two pooled [CLS] representations
  - Finetuning: 10 epochs, batch_size=128
============================================================================
"""

import torch
import torch.nn.functional as F
from transformers import ViltProcessor, ViltForImagesAndTextClassification
from PIL import Image
import requests
import time
import sys
from io import BytesIO

# ============================================================================
# Part 1: Model Loading
# ============================================================================

MODEL_ID = "dandelin/vilt-b32-finetuned-nlvr2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 70)
print("ViLT NLVR2 Visual Reasoning -- Model Loading")
print("=" * 70)

processor = ViltProcessor.from_pretrained(MODEL_ID)
model = ViltForImagesAndTextClassification.from_pretrained(MODEL_ID).to(DEVICE)
model.eval()

total_params = sum(p.numel() for p in model.parameters())
print(f"[OK] Parameters: {total_params/1e6:.1f}M")
print(f"[OK] Device: {DEVICE}")
print(f"[OK] Labels: {model.config.id2label}")
print()


# ============================================================================
# Part 2: Core NLVR2 Inference Function
# ============================================================================

def download_image(url: str) -> Image.Image:
    """Download image from URL with error handling."""
    resp = requests.get(url, stream=True, timeout=10)
    resp.raise_for_status()
    return Image.open(BytesIO(resp.content)).convert("RGB")


def nlvr2_predict(image1: Image.Image,
                  image2: Image.Image,
                  statement: str,
                  verbose: bool = True) -> dict:
    """
    NLVR2 visual reasoning: determine if a statement is True/False for an
    image pair.

    Args:
        image1: Left image (PIL Image)
        image2: Right image (PIL Image)
        statement: Natural language statement to verify
        verbose: Print detailed info

    Returns:
        dict with prediction, confidence, logits, probs, time_ms

    Architecture Note -- "Pair Method":
        1. Both images go through the SAME patch projection (2.4M params)
        2. Patch embeddings + text tokens are concatenated and fed to
           the Transformer encoder (12 layers, Pre-LN)
        3. The [CLS] tokens from both image streams are pooled separately
        4. The NLVR2 head concatenates:
           [pool1; pool2]  (1536 dims = 2 × 768)
           -> Linear(1536->1536) -> LayerNorm -> GELU -> Linear(1536->2)
    """

    if verbose:
        print(f"  Image1: {image1.size}")
        print(f"  Image2: {image2.size}")
        print(f'  Statement: "{statement}"')

    # ---- Preprocessing ----
    # ViltProcessor internally:
    #   a) ViltImageProcessor:
    #      - Resize shorter edge to 384, cap longer edge at 640
    #      - Pad to square, normalize with ImageNet stats
    #      - Split into 32x32 patches -> 12x12 = 144 patches/image
    #      - Output shape: (2, 3, H, W) for two images
    #   b) BertTokenizer (bert-base-uncased):
    #      - Tokenize: [CLS] tokens [SEP]
    #      - Max 40 tokens (NLVR2 statements are short)
    encoding = processor(
        [image1, image2],
        statement,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=40
    )

    if verbose:
        print(f"  pixel_values: {encoding.pixel_values.shape} = (2_imgs, 3_ch, H, W)")
        print(f"  input_ids: {encoding.input_ids.shape}")
        patches_per_img = (encoding.pixel_values.shape[2] // 32) * \
                          (encoding.pixel_values.shape[3] // 32)
        print(f"  patches/img: {patches_per_img}")

    # ---- Forward Pass ----
    # CRITICAL for NLVR2:
    #   pixel_values from processor: (2, 3, H, W)
    #   Model expects: (batch, 2, 3, H, W) -> unsqueeze(0)
    pixel_values = encoding.pixel_values.to(DEVICE)
    input_ids = encoding.input_ids.to(DEVICE)

    # Warmup + timed run
    with torch.no_grad():
        _ = model(input_ids=input_ids, pixel_values=pixel_values.unsqueeze(0))

    start = time.time()
    with torch.no_grad():
        outputs = model(input_ids=input_ids, pixel_values=pixel_values.unsqueeze(0))
    elapsed = (time.time() - start) * 1000

    # ---- Decode Output ----
    logits = outputs.logits[0]  # shape: (2,) = [false_score, true_score]
    probs = F.softmax(logits, dim=0)
    pred_idx = logits.argmax(-1).item()
    prediction = model.config.id2label[pred_idx]
    confidence = probs[pred_idx].item()

    if verbose:
        print(f"  +------------------------------------+")
        print(f"  | Prediction: {prediction:<23} |")
        print(f"  | Confidence: {confidence:.4f}                  |")
        for idx, label in sorted(model.config.id2label.items()):
            print(f"  | {label:<5} score: {probs[idx].item():+.4f}                |")
        print(f"  | Inference:  {elapsed:.1f} ms              |")
        print(f"  +------------------------------------+")

    return {
        "prediction": prediction,
        "confidence": confidence,
        "logits": logits.tolist(),
        "probs": probs.tolist(),
        "time_ms": elapsed
    }


# ============================================================================
# Part 3: Test Cases
# ============================================================================

print("=" * 70)
print("ViLT NLVR2 Visual Reasoning -- Test Cases")
print("=" * 70)
print()

# Using COCO images as NLVR2-style test pairs
# (NLVR2 official images are from Cornell; using COCO as fallback)
test_cases = [
    {
        "name": "Test 1: Cat comparison",
        "img1_url": "http://images.cocodataset.org/val2017/000000039769.jpg",
        "img2_url": "http://images.cocodataset.org/val2017/000000039769.jpg",
        "statement": "Both images show the same scene.",
        "explanation": "Same image twice -> statement should be True"
    },
    {
        "name": "Test 2: Object mismatch",
        "img1_url": "http://images.cocodataset.org/val2017/000000039769.jpg",
        "img2_url": "http://images.cocodataset.org/test2017/000000000001.jpg",
        "statement": "Both images contain exactly two cats.",
        "explanation": "Image 2 has a person on bicycle, not cats -> False"
    },
    {
        "name": "Test 3: Left-right count",
        "img1_url": "http://images.cocodataset.org/val2017/000000039769.jpg",
        "img2_url": "http://images.cocodataset.org/val2017/000000039769.jpg",
        "statement": "The left image contains at least one cat.",
        "explanation": "Image clearly has 2 cats -> True"
    },
    {
        "name": "Test 4: Vehicle check",
        "img1_url": "http://images.cocodataset.org/test2017/000000000001.jpg",
        "img2_url": "http://images.cocodataset.org/val2017/000000039769.jpg",
        "statement": "The left image shows a vehicle on a street.",
        "explanation": "Left image has bicycle on street -> True"
    },
    {
        "name": "Test 5: Contradiction",
        "img1_url": "http://images.cocodataset.org/val2017/000000039769.jpg",
        "img2_url": "http://images.cocodataset.org/test2017/000000000001.jpg",
        "statement": "Both images were taken indoors.",
        "explanation": "First indoors, second outdoors -> False"
    },
]

results = []
for i, case in enumerate(test_cases):
    print(f"\n{'='*50}")
    print(f"[Test {i+1}] {case['name']}")
    print(f"  Rationale: {case['explanation']}")

    try:
        img1 = download_image(case["img1_url"])
        img2 = download_image(case["img2_url"])
        result = nlvr2_predict(img1, img2, case["statement"])
        result["name"] = case["name"]
        result["statement"] = case["statement"]
        result["explanation"] = case["explanation"]
        results.append(result)
    except Exception as e:
        print(f"  [ERROR] {type(e).__name__}: {e}")


# ============================================================================
# Part 4: Summary Report
# ============================================================================

print("\n" + "=" * 70)
print("ViLT NLVR2 Visual Reasoning -- Summary Report")
print("=" * 70)
print()
print(f"  {'Test':<22} {'Pred':<8} {'Conf':<8} {'Time(ms)':<10}")
print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*10}")
for r in results:
    print(f"  {r['name']:<22} {r['prediction']:<8} {r['confidence']:.4f}   {r['time_ms']:.1f}")

if results:
    avg_time = sum(r["time_ms"] for r in results) / len(results)
    print(f"\n  Average inference time: {avg_time:.1f} ms")
    print(f"  Paper (V100): ~15 ms/sample")
    print(f"  Local (RTX 3060): {avg_time:.1f} ms/sample")
    print(f"\n  Paper NLVR2 test-P: 76.13 (ViLT-B/32)")

print()
print("=" * 70)
print("ViLT Architecture Summary (NLVR2 Perspective)")
print("=" * 70)
print("""
  +---------------------------------------------------+
  |                   INPUT LAYER                      |
  |  Image1 -> patch projection -> [v1](144 patches)   |
  |  Image2 -> patch projection -> [v2](144 patches)   |  <- SHARED params
  |  Text   -> token embedding   -> [t](N tokens)      |  <- from scratch
  |           + learnable type embeds + pos embeds      |
  +---------------------------+-----------------------+
                              v
  +---------------------------------------------------+
  |           Transformer Encoder x 12                 |
  |      ViT-B: H=768, MLP=3072, heads=12             |
  |      Pre-LayerNorm (unlike BERT Post-LN)           |
  |      Input: concat[v1_embeds; v2_embeds; t_embeds] |
  +------------+---------------------+----------------+
               v                     v
         [CLS1] pool           [CLS2] pool
               |                     |
               +----------+----------+
                          v
  +---------------------------------------------------+
  |              NLVR2 "Pair" Head                     |
  |  concat[pool1; pool2]  (1536 = 2 × 768)            |
  |  -> Linear(1536->1536) -> LayerNorm -> GELU         |
  |  -> Linear(1536->2)                                 |
  |  -> {True, False}                                 |
  +---------------------------------------------------+
""")

print("Environment:")
print(f"  Python: {sys.version.split()[0]}")
print(f"  PyTorch: {torch.__version__}")
print(f"  CUDA: {torch.version.cuda} (driver: 13.2)")
print(f"  GPU: {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'}")
print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"  Model params: {total_params/1e6:.1f}M")
