"""
sign_aug.py
Augmentation + "phone-like" degradation for sign sequences.

Data layout (same as capture_training_data.py / the app):
    X[n, 30, 252]  = [ positions (126) | velocities (126) ]
    positions  = 2 hand slots x 21 landmarks x (x, y, z)   (slot all-zero = no hand)
    velocities = pos[t] - pos[t-1], velocities[0] = 0

Every function works on POSITIONS only; velocities are always recomputed at the end,
so they stay consistent with the augmented positions.
"""
import numpy as np

NUM_FRAMES = 30
SLOT = 63           # 21 landmarks * 3
POS = 126           # 2 slots * 63


# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------
def recompute_deltas(pos):
    """pos (..., 30, 126) -> (..., 30, 252)"""
    vel = np.zeros_like(pos)
    vel[..., 1:, :] = pos[..., 1:, :] - pos[..., :-1, :]
    return np.concatenate([pos, vel], axis=-1).astype(np.float32)


def _present(p):
    """p (T, 2, 63) -> (T, 2) bool  (slot has any non-zero value)"""
    return np.abs(p).sum(axis=-1) > 0


def resample(frames, times, targets):
    """
    Linear interpolation in time (the same method the app uses).
    frames (n,126), times (n,) ascending, targets (m,) -> (m,126)
    A hand slot that is empty in either neighbour frame is NOT blended
    (that would drag landmarks toward 0): the nearer frame is used.
    """
    n = len(frames)
    j = np.clip(np.searchsorted(times, targets, side="right") - 1, 0, n - 2)
    t0, t1 = times[j], times[j + 1]
    w = np.clip((targets - t0) / np.maximum(t1 - t0, 1e-6), 0.0, 1.0)
    w = w[:, None, None]
    a = frames[j].reshape(-1, 2, SLOT)
    b = frames[j + 1].reshape(-1, 2, SLOT)
    both = (_present(a) & _present(b))[..., None]
    blend = a + (b - a) * w
    near = np.where(w < 0.5, a, b)
    return np.where(both, blend, near).reshape(-1, POS)


# ------------------------------------------------------------------
# single-factor operations (each takes/returns positions (30,126))
# ------------------------------------------------------------------
def op_low_fps(pos, rng, k_range):
    """Simulate the app capturing only k frames (random times), then resampling to 30."""
    k = int(rng.integers(k_range[0], k_range[1] + 1))
    t_cap = np.sort(rng.uniform(0, NUM_FRAMES - 1, k))
    cap = resample(pos, np.arange(NUM_FRAMES, dtype=np.float64), t_cap)
    targets = np.linspace(t_cap[0], t_cap[-1], NUM_FRAMES)
    return resample(cap, t_cap, targets)


def op_crop_stretch(pos, rng, crop_max):
    """Trim the start/end of the clip and stretch the rest back to 30 frames."""
    a = rng.uniform(0, crop_max)
    b = rng.uniform(0, crop_max)
    targets = np.linspace(a * (NUM_FRAMES - 1), (1 - b) * (NUM_FRAMES - 1), NUM_FRAMES)
    return resample(pos, np.arange(NUM_FRAMES, dtype=np.float64), targets)


def op_geometry(pos, rng, scale_range, shift, rot_deg):
    """Scale / rotate about the frame centre (0.5, 0.5), then shift. Same for all frames."""
    p = pos.reshape(NUM_FRAMES, 2, 21, 3).copy()
    present = np.abs(p).sum(axis=(2, 3)) > 0
    s = rng.uniform(*scale_range)
    sh = rng.uniform(-shift, shift, 2)
    th = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
    c, sn = np.cos(th), np.sin(th)
    R = np.array([[c, -sn], [sn, c]], dtype=np.float32)
    xy = (p[..., :2] - 0.5) @ R.T
    p[..., :2] = xy * s + 0.5 + sh
    p[..., 2] = p[..., 2] * s
    p *= present[..., None, None]
    return p.reshape(NUM_FRAMES, POS)


def op_jitter(pos, rng, std):
    """Independent per-landmark, per-frame noise (like MediaPipe jitter at low res)."""
    p = pos.reshape(NUM_FRAMES, 2, 21, 3).copy()
    present = np.abs(p).sum(axis=(2, 3)) > 0
    p[..., :2] += rng.normal(0.0, std, p[..., :2].shape)
    p[..., 2] += rng.normal(0.0, std * 0.5, p[..., 2].shape)
    p *= present[..., None, None]
    return p.reshape(NUM_FRAMES, POS)


def op_swap_hands(pos):
    p = pos.reshape(NUM_FRAMES, 2, SLOT)
    return p[:, ::-1, :].reshape(NUM_FRAMES, POS).copy()


# ------------------------------------------------------------------
# TRAINING augmentation (random mix, new draw every epoch)
# ------------------------------------------------------------------
TRAIN_CFG = dict(
    p_low_fps=0.50, k_range=(9, 22),          # low-FPS resample
    p_crop=0.25, crop_max=0.15,               # (only if no low-FPS)
    p_geom=0.80, scale_range=(0.55, 1.15), shift=0.08, rot_deg=10.0,
    p_jitter=0.70, jitter_max=0.006,
    p_swap=0.15,
)


def augment_sample(pos, rng, cfg=TRAIN_CFG):
    r = rng.random()
    if r < cfg["p_low_fps"]:
        pos = op_low_fps(pos, rng, cfg["k_range"])
    elif r < cfg["p_low_fps"] + cfg["p_crop"]:
        pos = op_crop_stretch(pos, rng, cfg["crop_max"])
    if rng.random() < cfg["p_geom"]:
        pos = op_geometry(pos, rng, cfg["scale_range"], cfg["shift"], cfg["rot_deg"])
    if rng.random() < cfg["p_jitter"]:
        pos = op_jitter(pos, rng, rng.uniform(0.0, cfg["jitter_max"]))
    if rng.random() < cfg["p_swap"]:
        pos = op_swap_hands(pos)
    return pos


def augment_batch(X, rng, cfg=TRAIN_CFG):
    """X (B,30,252) -> augmented (B,30,252) with consistent velocities."""
    out = np.empty((len(X), NUM_FRAMES, POS), dtype=np.float32)
    for i in range(len(X)):
        out[i] = augment_sample(X[i, :, :POS].astype(np.float32), rng, cfg)
    return recompute_deltas(out)


# ------------------------------------------------------------------
# EVALUATION degradation (deterministic given a seed)
# ------------------------------------------------------------------
def degrade(X, seed, scale_range=None, shift=0.0, rot_deg=0.0,
            jitter_range=None, k_range=None):
    """
    Apply only the factors that are given (None / 0 = off).
    Used to test one factor at a time, or all together (phone_like).
    """
    rng = np.random.default_rng(seed)
    out = np.empty((len(X), NUM_FRAMES, POS), dtype=np.float32)
    for i in range(len(X)):
        pos = X[i, :, :POS].astype(np.float32)
        if k_range is not None:
            pos = op_low_fps(pos, rng, k_range)
        if scale_range is not None or shift > 0 or rot_deg > 0:
            pos = op_geometry(pos, rng, scale_range or (1.0, 1.0), shift, rot_deg)
        if jitter_range is not None:
            pos = op_jitter(pos, rng, rng.uniform(*jitter_range))
        out[i] = pos
    return recompute_deltas(out)


PHONE_LIKE = dict(scale_range=(0.55, 0.90), shift=0.06, rot_deg=6.0,
                  jitter_range=(0.002, 0.005), k_range=(9, 16))


def phone_like(X, seed):
    return degrade(X, seed, **PHONE_LIKE)