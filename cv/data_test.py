import json

with open("coco/annotations/person_keypoints_val2017.json", "r", encoding="utf-8") as file:
    coco = json.load(file)

for name, value in coco.items():
    print(name, type(value).__name__, len(value))

print(coco["images"][0])
print(coco["annotations"][0].keys())
print(coco["annotations"][0]["bbox"])
print(coco["annotations"][0]["keypoints"])
print(coco["categories"][0]["keypoints"])