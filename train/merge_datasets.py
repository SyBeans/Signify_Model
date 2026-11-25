import numpy as np
import os

FER_PATH = os.path.expanduser("~/Signify/Signify_Model/landmarks/fer2025_v13_balanced")
RAF_PATH = os.path.expanduser("~/Signify/Signify_Model/landmarks/rafdb_extracted")
OUT_PATH = os.path.expanduser("~/Signify/Signify_Model/landmarks/fer_raf_merged")
os.makedirs(OUT_PATH, exist_ok=True)

GROUP_MAP = np.array([1, 1, 1, 0, 3, 1, 2], dtype=np.int32)  # 7->4 class

def load_all(prefix, path):
    X = np.load(f"{path}/X_{prefix}.npy").astype(np.float32)
    L = np.load(f"{path}/L_{prefix}.npy").astype(np.float32)
    E = np.load(f"{path}/E_{prefix}.npy").astype(np.float32)
    y7 = np.load(f"{path}/y_{prefix}.npy").astype(np.int32)   # ← keep 7-class
    return X, L, E, y7

for split in ("train", "val", "test"):
    Xf, Lf, Ef, y7f = load_all(split, FER_PATH)
    Xr, Lr, Er, y7r = load_all(split, RAF_PATH)

    # Sanity: both must be 7-class (0-6)
    assert y7f.max() <= 6 and y7r.max() <= 6, \
        f"❌ Labels not 0-6! y7f.max={y7f.max()}, y7r.max={y7r.max()}"

    print(f"\n{split.upper()}:")
    print(f"  FER2025: {len(Xf)} | 7-class: {np.bincount(y7f, minlength=7)}")
    print(f"  RAF-DB : {len(Xr)} | 7-class: {np.bincount(y7r, minlength=7)}")

    # Concatenate (7-class preserved)
    X = np.concatenate([Xf, Xr], axis=0)
    L = np.concatenate([Lf, Lr], axis=0)
    E = np.concatenate([Ef, Er], axis=0)
    y7 = np.concatenate([y7f, y7r], axis=0).astype(np.int32)

    # Shuffle
    p = np.random.permutation(len(X))
    X, L, E, y7 = X[p], L[p], E[p], y7[p]

    # Compute 4-class labels (for training)
    y4 = GROUP_MAP[y7].astype(np.int32)

    # Save BOTH versions
    np.save(f"{OUT_PATH}/X_{split}.npy", X)
    np.save(f"{OUT_PATH}/L_{split}.npy", L)
    np.save(f"{OUT_PATH}/E_{split}.npy", E)
    np.save(f"{OUT_PATH}/y_{split}.npy", y4)         # 4-class (0-3) — training uses this
    np.save(f"{OUT_PATH}/y7_{split}.npy", y7)        # 7-class (0-6) — diagnostics

    counts4 = np.bincount(y4, minlength=4)
    print(f"  → MERGED {len(X)}")
    print(f"     4-class: Pos {counts4[0]} Neg {counts4[1]} Sur {counts4[2]} Neu {counts4[3]}")
    print(f"     7-class: {np.bincount(y7, minlength=7)}")

print("\n✅ Done. Files saved to:", OUT_PATH)
print("   y_*.npy   (4-class, for training)")
print("   y7_*.npy  (7-class, for diagnostics)")