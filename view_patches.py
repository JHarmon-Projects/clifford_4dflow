import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# look at the patches the training would pick from one case
fname = sys.argv[1] if len(sys.argv) > 1 else "data/processed/GE_P001.npz"
d = np.load(fname)
mag = d["mag"]
mask = d["mask"] > 0
print("volume shape", mag.shape, "aorta voxels", mask.sum())

P = 32        # patch size (the thin direction is only 20 to 30 slices)
N = 10        # how many patches to look at
P_FG = 0.67   # chance a patch is centered on an aorta voxel, the rest are random

rng = np.random.default_rng(0)

# pad if the volume is smaller than a patch in any direction
pad = [(0, max(0, P - s)) for s in mag.shape]
mag = np.pad(mag, pad)
mask = np.pad(mask, pad)
shape = np.array(mag.shape)
aorta_idx = np.argwhere(mask)

def pick_patch():
    if rng.random() < P_FG and len(aorta_idx) > 0:
        c = aorta_idx[rng.integers(len(aorta_idx))]
    else:
        c = np.array([rng.integers(s) for s in shape])
    # keep the whole patch inside the volume
    return np.clip(c - P // 2, 0, shape - P)

starts = [pick_patch() for _ in range(N)]

# overview, max intensity projection through the thin direction with every patch as a box
fig, ax = plt.subplots(figsize=(6, 6))
ax.imshow(mag.max(axis=0), cmap="gray")
ax.contour(mask.max(axis=0).astype(float), levels=[0.5], colors="r", linewidths=0.8)
for i, s in enumerate(starts):
    ax.add_patch(Rectangle((s[2], s[1]), P, P, fill=False, edgecolor="c", linewidth=1))
    ax.text(s[2] + 1, s[1] + 4, str(i), color="c", fontsize=8)
ax.set_title("patch locations (red = aorta mask)")
ax.axis("off")
fig.savefig("figures/patch_overview.png", dpi=150, bbox_inches="tight")

# each patch, showing the slice with the most aorta in it
fig, axes = plt.subplots(2, N // 2, figsize=(3 * N // 2, 6))
for i, (s, ax) in enumerate(zip(starts, axes.ravel())):
    m = mag[s[0]:s[0]+P, s[1]:s[1]+P, s[2]:s[2]+P]
    k = mask[s[0]:s[0]+P, s[1]:s[1]+P, s[2]:s[2]+P]
    z = k.sum(axis=(1, 2)).argmax() if k.any() else P // 2
    ax.imshow(m[z], cmap="gray")
    if k[z].any():
        ax.contour(k[z].astype(float), levels=[0.5], colors="r", linewidths=0.8)
    ax.set_title(f"{i}: {100 * k.mean():.1f}% aorta", fontsize=9)
    ax.axis("off")
fig.tight_layout()
fig.savefig("figures/patch_grid.png", dpi=150, bbox_inches="tight")

fracs = [mask[s[0]:s[0]+P, s[1]:s[1]+P, s[2]:s[2]+P].mean() for s in starts]
print("aorta fraction per patch", np.round(fracs, 3))
plt.show()
