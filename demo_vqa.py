"""
ViLT VQA (Visual Question Answering) Demo
使用 HuggingFace 预训练模型，在 RTX 3060 上运行
"""
import torch
from transformers import ViltProcessor, ViltForQuestionAnswering
from PIL import Image
import requests
import time

MODEL_ID = "dandelin/vilt-b32-finetuned-vqa"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"设备: {DEVICE}")
print(f"GPU: {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'N/A'}")
print(f"加载模型: {MODEL_ID} ...")

processor = ViltProcessor.from_pretrained(MODEL_ID)
model = ViltForQuestionAnswering.from_pretrained(MODEL_ID).to(DEVICE)

print(f"模型加载完成! 参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
print()

test_cases = [
    {
        "image": "http://images.cocodataset.org/val2017/000000039769.jpg",
        "question": "How many cats are there?"
    },
    {
        "image": "http://images.cocodataset.org/val2017/000000039769.jpg",
        "question": "What color is the couch?"
    },
    {
        "image": "http://images.cocodataset.org/test2017/000000000001.jpg",
        "question": "What is in the image?"
    },
]

for i, test in enumerate(test_cases):
    print(f"[测试 {i+1}] 问题: {test['question']}")
    image = Image.open(requests.get(test["image"], stream=True).raw).convert("RGB")

    # Preprocess (not included in inference time per paper convention)
    encoding = processor(image, test["question"], return_tensors="pt").to(DEVICE)

    # Warmup (CUDA kernel compilation + cache)
    with torch.no_grad():
        _ = model(**encoding)

    # Timed inference (forward only)
    start = time.time()
    with torch.no_grad():
        outputs = model(**encoding)
    elapsed = (time.time() - start) * 1000

    idx = outputs.logits.argmax(-1).item()
    answer = model.config.id2label[idx]

    print(f"        答案: {answer}")
    print(f"        推理时间: {elapsed:.1f} ms (forward only; 论文V100 ~15ms)")
    print()
