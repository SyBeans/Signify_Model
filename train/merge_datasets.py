import numpy as np
import os

FER_PATH = os.path.expanduser("~/Signify/Signify_Model/landmarks/fer2025_v13_balanced")
RAF_PATH = os.path.expanduser("~/Signify/Signify_Model/landmarks/rafdb_extracted")
OUT_PATH = os.path.expanduser("~/Signify/Signify_Model/landmarks/fer_raf_merged")
os.makedirs(OUT_PATH, exist_ok=True)

GROUP_MAP = np.array([1, 1, 1, 0, 3, 1, 2], dtype=np.int32) # 7->4 class

def load_all(prefix, path):
    X = np.load(f"{path}/X_{prefix}.npy").astype(np.float32)
    L = np.load(f"{path}/L_{prefix}.npy").astype(np.float32)
    E = np.load(f"{path}/E_{prefix}.npy").astype(np.float32)
    y7 = np.load(f"{path}/y_{prefix}.npy")
    y4 = GROUP_MAP[y7]
    return X, L, E, y4

for split in ("train", "val", "test"):
    Xf, Lf, Ef, yf = load_all(split, FER_PATH)
    Xr, Lr, Er, yr = load_all(split, RAF_PATH)
    
    print(f"\n{split.upper()}:")
    print(f"  FER2025: {len(Xf)}")
    print(f"  RAF-DB : {len(Xr)}")
    
    # Concatenate
    X = np.concatenate([Xf, Xr], axis=0)
    L = np.concatenate([Lf, Lr], axis=0)
    E = np.concatenate([Ef, Er], axis=0)
    y = np.concatenate([yf, yr], axis=0)
    
    # Shuffle
    p = np.random.permutation(len(X))
    X, L, E, y = X[p], L[p], E[p], y[p]
    
    np.save(f"{OUT_PATH}/X_{split}.npy", X)
    np.save(f"{OUT_PATH}/L_{split}.npy", L)
    np.save(f"{OUT_PATH}/E_{split}.npy", E)
    np.save(f"{OUT_PATH}/y_{split}.npy", y)
    
    counts = np.bincount(y, minlength=4)
    print(f"  → MERGED {len(X)} | Pos {counts[0]} Neg {counts[1]} Sur {counts[2]} Neu {counts[3]}")