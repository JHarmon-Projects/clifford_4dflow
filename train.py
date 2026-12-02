import os
import csv
import time
from datetime import datetime
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, binary_erosion
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# trains one group, then tests it and runs the 90 degree rotation check
# run from the project folder:  python train.py --group A
# A = magnitude, B = magnitude + |v|, C = magnitude + vx, vy, vz (plain U-Net)
# D = clifford U-Net with magnitude + velocity, E = clifford U-Net with magnitude only
# F = steerable clifford U-Net with magnitude + velocity, G = steerable clifford U-Net with magnitude only
# (A vs C changes only the input, C vs D changes only the network, E vs D is the input change inside clifford)
parser = argparse.ArgumentParser()
parser.add_argument("--group", default="A")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--steps", type=int, default=50)   # training steps per epoch
parser.add_argument("--batch", type=int, default=4)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--patch", type=int, default=32)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--fold", type=int, default=0)
parser.add_argument("--nfolds", type=int, default=4)
parser.add_argument("--width", type=int, default=0)   # 0 means the default width for that group
parser.add_argument("--vthr", type=float, default=0.05)   # velocity set to 0 where magnitude is below this
args = parser.parse_args()

for f in ["logs", "checkpoints", "results", "figures"]:
    os.makedirs(f, exist_ok=True)
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
P = args.patch
tag = f"group{args.group}_fold{args.fold}_seed{args.seed}"


def note(msg):
    # milestone with a timestamp, printed and also added to logs/progress.txt
    line = f"[{datetime.now():%H:%M:%S}] {tag}: {msg}"
    print(line, flush=True)
    with open("logs/progress.txt", "a") as f:
        f.write(line + "\n")


gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "no GPU"
note(f"started on {dev} ({gpu}), fold {args.fold}")

# k-fold split by patient, every case is a test case in exactly one fold
PROC = "data/processed"
all_cases = sorted(f[:-4] for f in os.listdir(PROC) if f.endswith(".npz"))
folds = [all_cases[i::args.nfolds] for i in range(args.nfolds)]
test_cases = folds[args.fold]
val_cases = folds[(args.fold + 1) % args.nfolds][:1]
train_cases = [c for c in all_cases if c not in test_cases + val_cases]
print("train", train_cases, "\nval", val_cases, "\ntest", test_cases, "\ndevice", dev)


def load(name):
    d = np.load(f"{PROC}/{name}.npz")
    mag = d["mag"]
    vel = (d["vel"] / d["venc"].max()).astype(np.float32)   # velocity scaled by VENC
    mask = d["mask"].astype(np.float32)
    # velocity is just phase noise where there is almost no signal (air, lungs), so zero it there
    low = mag < args.vthr
    vel[:, low] = 0
    lost = (low & (mask > 0)).sum() / max(mask.sum(), 1)
    if lost > 0.05:
        print(f"  WARNING {name}: {100 * lost:.0f}% of aorta voxels are below the velocity threshold")
    with open(f"data/raw/{name}/params.csv") as f:
        res = float(next(csv.DictReader(f))["resolution"].split(";")[0])
    # padded copies so a full patch always fits (the thin direction can be < 32)
    pad = [(0, max(0, P - s)) for s in mag.shape]
    case = {"name": name, "mag": mag, "vel": vel, "mask": mask, "res": res,
            "pmag": np.pad(mag, pad), "pmask": np.pad(mask, pad), "pvel": np.pad(vel, [(0, 0)] + pad)}
    case["aorta"] = np.argwhere(case["pmask"] > 0)
    return case


def make_input(mag, vel, group):
    if group == "A":
        x = mag[None]
    elif group == "B":
        x = np.stack([mag, np.sqrt((vel ** 2).sum(0))])
    elif group == "C":
        x = np.concatenate([mag[None], vel])
    elif group in ["E", "G"]:
        x = np.zeros((8,) + mag.shape, np.float32)
        x[0] = mag
    else:
        # multivector with 8 parts per voxel (1, e1, e2, e12, e3, e13, e23, e123)
        # magnitude goes in the scalar, velocity in the 3 vector parts, rest stays 0
        x = np.zeros((8,) + mag.shape, np.float32)
        x[0], x[1], x[2], x[4] = mag, vel[0], vel[1], vel[2]
    return x.astype(np.float32)


def rot90(mag, mask, vel):
    # turn the volume 90 deg in the big plane (axes 1, 2) and turn the velocity arrows with it
    mag = np.rot90(mag, 1, axes=(1, 2))
    mask = np.rot90(mask, 1, axes=(1, 2))
    vel = np.rot90(vel, 1, axes=(2, 3))
    vel = np.stack([vel[0], -vel[2], vel[1]])
    return mag.copy(), mask.copy(), vel.copy()


def augment(mag, vel, mask):
    # random flips (flip the matching velocity component too) and a random 90 deg turn
    for ax in range(3):
        if rng.random() < 0.5:
            mag, mask = np.flip(mag, ax), np.flip(mask, ax)
            vel = np.flip(vel, ax + 1).copy()
            vel[ax] = -vel[ax]
    if rng.random() < 0.5:
        mag, mask, vel = rot90(mag, mask, vel)
    return mag.copy(), vel.copy(), mask.copy()


def sample_batch(data):
    xs, ys = [], []
    for _ in range(args.batch):
        d = data[rng.integers(len(data))]
        shape = np.array(d["pmag"].shape)
        # 2/3 of patches centered on aorta, the rest anywhere
        if rng.random() < 0.67:
            c = d["aorta"][rng.integers(len(d["aorta"]))]
        else:
            c = np.array([rng.integers(s) for s in shape])
        s = np.clip(c - P // 2, 0, shape - P)
        sl = (slice(s[0], s[0] + P), slice(s[1], s[1] + P), slice(s[2], s[2] + P))
        mag, vel, mask = augment(d["pmag"][sl], d["pvel"][(slice(None),) + sl], d["pmask"][sl])
        xs.append(make_input(mag, vel, args.group))
        ys.append(mask[None])
    return torch.from_numpy(np.stack(xs)).to(dev), torch.from_numpy(np.stack(ys)).to(dev)


# ---------------- plain 3D U-Net (groups A, B, C) ----------------
def block(cin, cout):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1), nn.BatchNorm3d(cout), nn.ReLU(),
                         nn.Conv3d(cout, cout, 3, padding=1), nn.BatchNorm3d(cout), nn.ReLU())


class UNet3D(nn.Module):
    def __init__(self, cin, c=16):
        super().__init__()
        self.e1, self.e2, self.b = block(cin, c), block(c, 2 * c), block(2 * c, 4 * c)
        self.d2, self.d1 = block(6 * c, 2 * c), block(3 * c, c)
        self.out = nn.Conv3d(c, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool3d(e1, 2))
        b = self.b(F.max_pool3d(e2, 2))
        d2 = self.d2(torch.cat([F.interpolate(b, scale_factor=2, mode="trilinear"), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2, mode="trilinear"), e1], 1))
        return self.out(d1)


# ---------------- clifford 3D U-Net (group D) ----------------
def blade_sign(a, b):
    # sign from reordering e1, e2, e3 when multiplying blade a by blade b (blades as bitmasks)
    s, a = 0, a >> 1
    while a:
        s += bin(a & b).count("1")
        a >>= 1
    return -1.0 if s % 2 else 1.0


class CliffordConv3d(nn.Module):
    # every weight is a multivector, and it gets combined with the input using the geometric product
    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.cin, self.cout, self.k = cin, cout, k
        self.w = nn.Parameter(torch.randn(8, cout, cin, k, k, k) / np.sqrt(8 * cin * k ** 3))
        self.bias = nn.Parameter(torch.zeros(cout))   # only on the scalar part
        T = torch.zeros(8, 8, 8)                       # T[b, a, c] = sign when blade b * blade a = blade c
        for b in range(8):
            for a in range(8):
                T[b, a, a ^ b] = blade_sign(b, a)
        self.register_buffer("T", T)

    def forward(self, x):
        K = torch.einsum("bac,boixyz->ociaxyz", self.T, self.w)
        K = K.reshape(self.cout * 8, self.cin * 8, self.k, self.k, self.k)
        b8 = torch.zeros(self.cout, 8, device=x.device)
        b8[:, 0] = self.bias
        return F.conv3d(x, K, bias=b8.flatten(), padding=self.k // 2)


GRADE = [bin(i).count("1") for i in range(8)]   # grade of each blade


class SteerableCliffordConv3d(nn.Module):
    # clifford-steerable conv (Zhdanov et al. 2024), rewritten in pytorch from their jax code
    # 1) kernel: at each offset x the kernel is a multivector made only from x itself, a(r) + b(r) x,
    #    which is all an O(3) equivariant function of one vector can make (their kernel network output).
    #    on a 3x3x3 grid r only takes 4 values, so a and b are just learned per shell (per value of r)
    # 2) kernel head: the kernel is combined with the input by a geometric product where each
    #    grade path gets its own learned weight (their weighted cayley table)
    # rotating the input then rotates the output the same way, by construction
    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.cin, self.cout, self.k = cin, cout, k
        g = np.stack(np.meshgrid(*[np.arange(k) - k // 2] * 3, indexing="ij"), -1).reshape(-1, 3)
        g = g / max(k // 2, 1)
        r2 = np.round((g ** 2).sum(1), 6)
        shells = np.unique(r2)
        self.register_buffer("shell_id", torch.tensor([int(np.where(shells == v)[0][0]) for v in r2]))
        vec = np.zeros((len(g), 8), np.float32)   # offset as a vector multivector, axes 0,1,2 -> e1,e2,e3
        vec[:, 1], vec[:, 2], vec[:, 4] = g[:, 0], g[:, 1], g[:, 2]
        self.register_buffer("vec", torch.tensor(vec))
        T = torch.zeros(8, 8, 8)
        for b in range(8):
            for a in range(8):
                T[b, a, a ^ b] = blade_sign(b, a)
        self.register_buffer("T", T)
        # which (kernel grade, input grade, output grade) paths exist in the geometric product
        paths = torch.zeros(4, 4, 4, dtype=torch.bool)
        for b in range(8):
            for a in range(8):
                paths[GRADE[b], GRADE[a], GRADE[a ^ b]] = True
        self.register_buffer("paths", paths)
        self.register_buffer("gidx", torch.tensor(GRADE))
        ns = len(shells)
        self.a = nn.Parameter(torch.randn(cout, cin, ns) / np.sqrt(k ** 3))
        self.b = nn.Parameter(torch.randn(cout, cin, ns) / np.sqrt(k ** 3))
        self.w = nn.Parameter(torch.randn(cout, cin, int(paths.sum())) / np.sqrt(cin * 4))
        self.bias = nn.Parameter(torch.zeros(cout))   # only on the scalar part

    def forward(self, x):
        # kernel multivector at every offset, shape (out, in, offsets, 8)
        kern = self.b[:, :, self.shell_id, None] * self.vec[None, None]
        kern[..., 0] = kern[..., 0] + self.a[:, :, self.shell_id]
        # learned weight for every grade path, spread out to every blade triple
        wg = torch.zeros(self.cout, self.cin, 4, 4, 4, device=x.device)
        wg[:, :, self.paths] = self.w
        wb = wg[:, :, self.gidx][:, :, :, self.gidx][:, :, :, :, self.gidx]   # (o, i, 8, 8, 8)
        W = torch.einsum("oipk,oikml,kml->olimp", kern, wb, self.T)
        W = W.reshape(self.cout * 8, self.cin * 8, self.k, self.k, self.k)
        b8 = torch.zeros(self.cout, 8, device=x.device)
        b8[:, 0] = self.bias
        return F.conv3d(x, W, bias=b8.flatten(), padding=self.k // 2)


def mv_act(x, c):
    # scale each multivector channel by a sigmoid of its scalar part, so the direction is kept
    B = x.shape[0]
    x = x.view(B, c, 8, *x.shape[2:])
    x = x * torch.sigmoid(x[:, :, :1])
    return x.view(B, c * 8, *x.shape[3:])


class CliffBlock(nn.Module):
    def __init__(self, cin, cout, conv=None):
        super().__init__()
        conv = conv or CliffordConv3d
        self.c1, self.c2, self.cout = conv(cin, cout), conv(cout, cout), cout

    def forward(self, x):
        return mv_act(self.c2(mv_act(self.c1(x), self.cout)), self.cout)


class CliffordUNet3D(nn.Module):
    def __init__(self, c=6, conv=None):   # 6 multivector channels keeps the plain clifford size close to the U-Net
        super().__init__()
        conv = conv or CliffordConv3d
        self.e1, self.e2, self.b = CliffBlock(1, c, conv), CliffBlock(c, 2 * c, conv), CliffBlock(2 * c, 4 * c, conv)
        self.d2, self.d1 = CliffBlock(6 * c, 2 * c, conv), CliffBlock(3 * c, c, conv)
        self.out = conv(c, 1, k=1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool3d(e1, 2))
        b = self.b(F.avg_pool3d(e2, 2))
        d2 = self.d2(torch.cat([F.interpolate(b, scale_factor=2, mode="trilinear"), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2, mode="trilinear"), e1], 1))
        return self.out(d1)[:, :1]   # scalar part is the mask logit


def loss_fn(logit, y):
    p = torch.sigmoid(logit)
    soft_dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(logit, y) + soft_dice


def predict(model, mag, vel):
    # whole volume at once, padded so each size divides by 4 for the two poolings
    x = make_input(mag, vel, args.group)
    sh = mag.shape
    x = np.pad(x, [(0, 0)] + [(0, (-s) % 4) for s in sh])
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(x)[None].to(dev)))[0, 0].cpu().numpy()
    return p[:sh[0], :sh[1], :sh[2]]


def dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum() + 1e-8)


def hd95(a, b, res):
    if a.sum() == 0 or b.sum() == 0:
        return np.nan
    sa, sb = a & ~binary_erosion(a), b & ~binary_erosion(b)
    d = np.concatenate([distance_transform_edt(~b)[sa], distance_transform_edt(~a)[sb]])
    return np.percentile(d, 95) * res


def rotation_check(model, d):
    # predict, then predict on the rotated case and turn it back. 1.0 means fully consistent
    p1 = predict(model, d["mag"], d["vel"]) > 0.5
    mag_r, _, vel_r = rot90(d["mag"], d["mask"], d["vel"])
    p2 = np.rot90(predict(model, mag_r, vel_r) > 0.5, -1, axes=(1, 2))
    return dice(p1, p2)


# ---------------- train ----------------
train = [load(c) for c in train_cases]
val = [load(c) for c in val_cases]
test = [load(c) for c in test_cases]
note(f"loaded {len(train)} train, {len(val)} val, {len(test)} test cases")

cin = {"A": 1, "B": 2, "C": 4}
if args.group in ["D", "E"]:
    model = CliffordUNet3D(c=args.width or 6)
elif args.group in ["F", "G"]:
    model = CliffordUNet3D(c=args.width or 16, conv=SteerableCliffordConv3d)
else:
    model = UNet3D(cin[args.group])
model = model.to(dev)
nparams = sum(p.numel() for p in model.parameters())
note(f"model built, {nparams} trainable parameters")
opt = torch.optim.Adam(model.parameters(), lr=args.lr)

log = open(f"logs/{tag}.csv", "w")
log.write("epoch,train_loss,val_dice,minutes\n")
best, t0 = -1, time.time()
for ep in range(1, args.epochs + 1):
    model.train()
    tot = 0
    for _ in range(args.steps):
        x, y = sample_batch(train)
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item()
        if ep == 1 and tot > 0 and _ == 0:
            note(f"first training step ok ({time.time() - t0:.1f} s in)")
    model.eval()
    vd = np.mean([dice(predict(model, d["mag"], d["vel"]) > 0.5, d["mask"] > 0) for d in val])
    mins = (time.time() - t0) / 60
    log.write(f"{ep},{tot / args.steps:.4f},{vd:.4f},{mins:.2f}\n")
    log.flush()
    print(f"epoch {ep}  loss {tot / args.steps:.4f}  val dice {vd:.4f}  {mins:.1f} min")
    if vd > best:
        best = vd
        torch.save(model.state_dict(), f"checkpoints/{tag}.pt")
    if ep == 1:
        note(f"epoch 1 done in {mins:.1f} min, whole run should take about {mins * args.epochs:.0f} min")
    elif ep % 10 == 0:
        note(f"epoch {ep}/{args.epochs}, val dice {vd:.3f}, best so far {best:.3f}, {mins:.1f} min in")

# ---------------- test with the best checkpoint ----------------
model.load_state_dict(torch.load(f"checkpoints/{tag}.pt", map_location=dev))
model.eval()
rows = []
for d in test:
    pred = predict(model, d["mag"], d["vel"]) > 0.5
    gt = d["mask"] > 0
    rows.append([d["name"], dice(pred, gt), hd95(pred, gt, d["res"]), rotation_check(model, d)])
    print(f"test {d['name']}: dice {rows[-1][1]:.4f}  hd95 {rows[-1][2]:.1f} mm  rotation check {rows[-1][3]:.4f}")

with open(f"results/{tag}.csv", "w") as f:
    f.write(f"# params {nparams}, best val dice {best:.4f}, train minutes {(time.time() - t0) / 60:.1f}\n")
    f.write("case,dice,hd95_mm,rotation_check\n")
    for r in rows:
        f.write(f"{r[0]},{r[1]:.4f},{r[2]:.2f},{r[3]:.4f}\n")
    m = np.nanmean(np.array([r[1:] for r in rows], float), axis=0)
    f.write(f"mean,{m[0]:.4f},{m[1]:.2f},{m[2]:.4f}\n")

# picture of the first test case, green = reference mask, red = prediction
if test:
    d = test[0]
    pred = predict(model, d["mag"], d["vel"]) > 0.5
    z = d["mask"].sum(axis=(1, 2)).argmax()
    plt.figure(figsize=(5, 5))
    plt.imshow(d["mag"][z], cmap="gray")
    plt.contour(d["mask"][z], levels=[0.5], colors="g", linewidths=1)
    if pred[z].any():
        plt.contour(pred[z].astype(float), levels=[0.5], colors="r", linewidths=1)
    plt.title(f"group {args.group}, {d['name']} (green ref, red pred)")
    plt.axis("off")
    plt.savefig(f"figures/pred_{tag}.png", dpi=150, bbox_inches="tight")
mean_d = np.nanmean([r[1] for r in rows]) if rows else float("nan")
note(f"finished, mean test dice {mean_d:.3f}, total {(time.time() - t0) / 60:.1f} min")
