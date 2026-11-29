import os, tarfile, random
import numpy as np, cv2
from collections import Counter

PATH = os.path.expanduser("~/Signify/Signify_Model/datasets/FER2025")
CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

for cls in CLASSES:
    with tarfile.open(f"{PATH}/{cls}.tar") as t:
        members = [m for m in t.getmembers()
                   if m.isfile() and m.name.lower().endswith(('.jpg', '.jpeg', '.png'))]
        sample = random.sample(members, min(300, len(members)))
        sizes = []
        for m in sample:
            img = cv2.imdecode(np.frombuffer(t.extractfile(m).read(), np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                sizes.append(img.shape[:2])
    hs = np.array([s[0] for s in sizes]); ws = np.array([s[1] for s in sizes])
    common = Counter(sizes).most_common(2)
    print(f"{cls:<9} files={len(members):>7}  height min/median/max = {hs.min()}/{int(np.median(hs))}/{hs.max()}"
          f"  width median = {int(np.median(ws))}  most common = {common}")