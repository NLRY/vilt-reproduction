"""
ViLT 图文检索 (Image-Text Retrieval) Demo
计算图像与文本之间的相似度分数
"""
import torch
from transformers import ViltProcessor, ViltForImageAndTextRetrieval
from PIL import Image
import requests
import time

MODEL_ID = "dandelin/vilt-b32-finetuned-coco"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"设备: {DEVICE}")
print(f"加载模型: {MODEL_ID} ...")

processor = ViltProcessor.from_pretrained(MODEL_ID)
model = ViltForImageAndTextRetrieval.from_pretrained(MODEL_ID).to(DEVICE)

print(f"模型加载完成! 参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")
print()

# 测试图片 + 多个候选文本
test_cases = [
    {
        "image": "http://images.cocodataset.org/val2017/000000039769.jpg",
        "captions": [
            "Two cats sitting on a pink couch",
            "A dog playing in the park",
            "A car driving on the highway"
        ]
    },
    {
        "image": "http://images.cocodataset.org/test2017/000000000001.jpg",
        "captions": [
            "A man riding a bicycle on a street",
            "A cat sleeping on a bed",
            "An airplane flying in the sky"
        ]
    },
]

for i, test in enumerate(test_cases):
    print(f"[测试 {i+1}] 图片: {test['image'][-30:]}")
    image = Image.open(requests.get(test["image"], stream=True).raw).convert("RGB")

    # 计算每个文本与图像的相似度
    scores = []
    start = time.time()
    for caption in test["captions"]:
        encoding = processor(image, caption, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = model(**encoding)
        score = outputs.logits.item()
        scores.append(score)

    elapsed = (time.time() - start) * 1000
    
    # 输出排序结果
    ranked = sorted(zip(test["captions"], scores), key=lambda x: x[1], reverse=True)
    for rank, (caption, score) in enumerate(ranked):
        marker = " ←" if rank == 0 else ""
        print(f"  [{rank+1}] score={score:.3f}: \"{caption}\"{marker}")
    print(f"  推理时间: {elapsed:.1f} ms")
    print()
