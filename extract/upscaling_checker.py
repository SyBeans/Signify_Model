import os, tarfile, random
import numpy as np, cv2, mediapipe as mp

PATH = os.path.expanduser("~/Signify/Signify_Model/datasets/FER2025")
CLS, N = "Sad", 200
fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                     refine_landmarks=False, min_detection_confidence=0.3)

def lm(img):
    r = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not r.multi_face_landmarks:
        return None
    return np.array([[p.x, p.y] for p in r.multi_face_landmarks[0].landmark], np.float32)

def norm(c):
    c = c - c.mean(0)
    return c / np.linalg.norm(c, axis=1).max()

diffs, det_small, det_up, total = [], 0, 0, 0
with tarfile.open(f"{PATH}/{CLS}.tar") as t:
    ms = [m for m in t.getmembers() if m.isfile() and m.name.lower().endswith(('.jpg', '.jpeg', '.png'))]
    for m in random.sample(ms, N):
        img = cv2.imdecode(np.frombuffer(t.extractfile(m).read(), np.uint8), 1)
        if img is None or img.shape[:2] != (75, 75):
            continue
        total += 1
        a = lm(img)
        b = lm(cv2.resize(img, (300, 300), interpolation=cv2.INTER_CUBIC))
        det_small += a is not None
        det_up += b is not None
        if a is not None and b is not None:
            diffs.append(np.linalg.norm(norm(a) - norm(b), axis=1).mean())

d = np.array(diffs) * 100
print(f"images: {total} | detected at 75px: {det_small} | detected at 300px: {det_up}")
print(f"mean landmark shift (% of face size): mean={d.mean():.2f}  median={np.median(d):.2f}  p90={np.percentile(d, 90):.2f}")