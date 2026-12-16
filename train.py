import os
import csv
import time
from datetime import datetime
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, binary_erosion, rotate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# trains one group on one fold, then tests it, also on rotated volumes
# run from the project folder:  python train.py --group A --fold 0
# A = mag, B = mag + |v|, C = mag + vx vy vz   (plain U-Net: batch norm, relu, max pool)
# I = mag, H = mag + vx vy vz                  (matched U-Net: no norm, silu, avg pool, same as the clifford nets)
# D = clifford mag + vel, E = clifford mag only
# F = steerable mag + vel, G = steerable mag only
# extras: --noaug no flips/turns, --ntrain N only N training patients, --lam symmetry penalty,
#         --norm equivariant norm in the clifford nets, --eval_only + --test_dir to test saved models on other data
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
parser.add_argument("--width", type=int, default=0)   # 0 = default width for that group
parser.add_argument("--vthr", type=float, default=0.05)   # velocity set to 0 where magnitude is below this
parser.add_argument("--noaug", action="store_true")
parser.add_argument("--ntrain", type=int, default=0)   # 0 = all training patients
parser.add_argument("--lam", type=float, default=0)
parser.add_argument("--norm", action="store_true")
parser.add_argument("--angles", default="0,15,30,45,60,75,90")
parser.add_argument("--eval_only", action="store_true")
parser.add_argument("--test_dir", default="")
args = parser.parse_args()

for f in ["logs", "checkpoints", "results", "figures"]:
    os.makedirs(f, exist_ok=True)
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
P = args.patch

# the name says everything about the run, so different settings never overwrite each other
extra = ""
if args.noaug:
    extra += "_noaug"
if args.norm:
    extra += "_norm"
if args.ntrain:
    extra += f"_n{args.ntrain}"
if args.lam:
    extra += f"_lam{args.lam:g}"
tag = f"group{args.group}{extra}_fold{args.fold}_seed{args.seed}"

if os.path.exists(f"results/{tag}.csv") and not args.eval_only:
    print(tag, "already done, skipping")
    raise SystemExit


def note(msg):
    # timestamped line, printed and added to logs/progress.txt
    line = f"[{datetime.now():%H:%M:%S}] {tag}: {msg}"
    print(line, flush=True)
    with open("logs/progress.txt", "a") as f:
        f.write(line + "\n")


gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "no GPU"
note(f"started on {dev} ({gpu})")

# k-fold split by patient, every case is a test case in exactly one fold
PROC = "data/processed"
all_cases = sorted(f[:-4] for f in os.listdir(PROC) if f.endswith(".npz"))
folds = [all_cases[i::args.nfolds] for i in range(args.nfolds)]
test_cases = folds[args.fold]
val_cases = folds[(args.fold + 1) % args.nfolds][:1]
train_cases = [c for c in all_cases if c not in test_cases + val_cases]
if args.ntrain:
    # same random patients for every group and seed, so the small data runs line up
    pick = np.random.default_rng(100 + args.fold).choice(len(train_cases), args.ntrain, replace=False)
    train_cases = [train_cases[i] for i in sorted(pick)]
print("train", train_cases, "\nval", val_cases, "\ntest", test_cases, "\ndevice", dev)


def load(name, folder=PROC):
    d = np.load(f"{folder}/{name}.npz")
    mag = d["mag"]
    vel = (d["vel"] / d["venc"].max()).astype(np.float32)   # velocity scaled by VENC
    mask = d["mask"].astype(np.float32)
    # velocity is just phase noise where theres almost no signal (air, lungs), so zero it there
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
    if group in ["A", "I"]:
        x = mag[None]
    elif group == "B":
        x = np.stack([mag, np.sqrt((vel ** 2).sum(0))])
    elif group in ["C", "H"]:
        x = np.concatenate([mag[None], vel])
    elif group in ["E", "G"]:
        x = np.zeros((8,) + mag.shape, np.float32)
        x[0] = mag
    else:
        # multivector, 8 parts per voxel (1, e1, e2, e12, e3, e13, e23, e123)
        # mag in the scalar, velocity in the 3 vector parts, rest stays 0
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


def turn_any(mag, mask, vel, angle):
    # same idea as rot90 but any angle, with linear interpolation. the volume grows so nothing gets cut off
    # (only turned in the big plane since the slab is only 20-30 slices thick)
    if angle == 0:
        return mag, mask, vel
    spin = lambda a: rotate(a, angle, axes=(1, 2), order=1, reshape=True)
    mag = spin(mag)
    mask = (spin(mask) > 0.5).astype(np.float32)
    v = [spin(vel[i]) for i in range(3)]
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    # at 90 deg this gives the same arrows as rot90 above (checked)
    vel = np.stack([v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]]).astype(np.float32)
    return mag.astype(np.float32), mask, vel


def augment(mag, vel, mask):
    if args.noaug:
        return mag.copy(), vel.copy(), mask.copy()
    # random flips (flip the matching velocity part too) and a random 90 deg turn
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


def turn_batch(x):
    # torch version of rot90 for a batch of input patches, for the symmetry penalty
    x = torch.rot90(x, 1, dims=(3, 4)).clone()
    if args.group in ["C", "H"]:
        x[:, 2], x[:, 3] = -x[:, 3].clone(), x[:, 2].clone()
    elif args.group in ["D", "F"]:
        x[:, 2], x[:, 4] = -x[:, 4].clone(), x[:, 2].clone()   # e2 and e3 parts
    return x


# ---------------- plain and matched 3D U-Nets (groups A, B, C, H, I) ----------------
def block(cin, cout, matched=False):
    if matched:
        # no batch norm + silu, to line up with the clifford blocks (silu is what the clifford gate does to a plain number)
        return nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1), nn.SiLU(),
                             nn.Conv3d(cout, cout, 3, padding=1), nn.SiLU())
    return nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1), nn.BatchNorm3d(cout), nn.ReLU(),
                         nn.Conv3d(cout, cout, 3, padding=1), nn.BatchNorm3d(cout), nn.ReLU())


class UNet3D(nn.Module):
    def __init__(self, cin, c=16, matched=False):
        super().__init__()
        self.pool = F.avg_pool3d if matched else F.max_pool3d
        self.e1, self.e2, self.b = block(cin, c, matched), block(c, 2 * c, matched), block(2 * c, 4 * c, matched)
        self.d2, self.d1 = block(6 * c, 2 * c, matched), block(3 * c, c, matched)
        self.out = nn.Conv3d(c, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1, 2))
        b = self.b(self.pool(e2, 2))
        d2 = self.d2(torch.cat([F.interpolate(b, scale_factor=2, mode="trilinear"), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2, mode="trilinear"), e1], 1))
        return self.out(d1)


# ---------------- clifford 3D U-Nets (groups D to G) ----------------
def blade_sign(a, b):
    # sign from reordering e1, e2, e3 when multiplying blade a by blade b (blades as bitmasks)
    s, a = 0, a >> 1
    while a:
        s += bin(a & b).count("1")
        a >>= 1
    return -1.0 if s % 2 else 1.0


class CliffordConv3d(nn.Module):
    # every weight is a multivector, combined with the input using the geometric product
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
    # kernel at offset x is a(r) + b(r) x, the only thing an O(3) equivariant function of one vector can make.
    # r only takes 4 values on a 3x3x3 grid so a and b are learned per value of r.
    # then a geometric product with its own weight for each grade path (their weighted cayley table)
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
        # which (kernel grade, input grade, output grade) paths show up in the geometric product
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
        kern = self.b[:, :, self.shell_id, None] * self.vec[None, None]   # (out, in, offsets, 8)
        kern[..., 0] = kern[..., 0] + self.a[:, :, self.shell_id]
        wg = torch.zeros(self.cout, self.cin, 4, 4, 4, device=x.device)
        wg[:, :, self.paths] = self.w
        wb = wg[:, :, self.gidx][:, :, :, self.gidx][:, :, :, :, self.gidx]   # (o, i, 8, 8, 8)
        W = torch.einsum("oipk,oikml,kml->olimp", kern, wb, self.T)
        W = W.reshape(self.cout * 8, self.cin * 8, self.k, self.k, self.k)
        b8 = torch.zeros(self.cout, 8, device=x.device)
        b8[:, 0] = self.bias
        return F.conv3d(x, W, bias=b8.flatten(), padding=self.k // 2)


class MVNorm(nn.Module):
    # batch norm for multivectors. only rescales each channel by its average size (all 8 parts together),
    # no mean subtraction, so turning the input doesnt change anything and equivariance is kept
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.gain = nn.Parameter(torch.ones(c))
        self.register_buffer("running", torch.ones(c))

    def forward(self, x):
        y = x.view(x.shape[0], self.c, 8, *x.shape[2:])
        if self.training:
            ms = (y ** 2).sum(2).mean(dim=(0, 2, 3, 4))
            self.running = 0.9 * self.running + 0.1 * ms.detach()
        else:
            ms = self.running
        scale = self.gain / torch.sqrt(ms + 1e-5)
        return (y * scale.view(1, self.c, 1, 1, 1, 1)).view_as(x)


def mv_act(x, c):
    # scale each multivector channel by a sigmoid of its scalar part, so the direction is kept
    B = x.shape[0]
    x = x.view(B, c, 8, *x.shape[2:])
    x = x * torch.sigmoid(x[:, :, :1])
    return x.view(B, c * 8, *x.shape[3:])


class CliffBlock(nn.Module):
    def __init__(self, cin, cout, conv=None, norm=False):
        super().__init__()
        conv = conv or CliffordConv3d
        self.c1, self.c2, self.cout = conv(cin, cout), conv(cout, cout), cout
        self.n1 = MVNorm(cout) if norm else nn.Identity()
        self.n2 = MVNorm(cout) if norm else nn.Identity()

    def forward(self, x):
        x = mv_act(self.n1(self.c1(x)), self.cout)
        return mv_act(self.n2(self.c2(x)), self.cout)


class CliffordUNet3D(nn.Module):
    def __init__(self, c=6, conv=None, norm=False):   # 6 channels keeps the plain clifford size close to the U-Net
        super().__init__()
        conv = conv or CliffordConv3d
        self.e1, self.e2 = CliffBlock(1, c, conv, norm), CliffBlock(c, 2 * c, conv, norm)
        self.b = CliffBlock(2 * c, 4 * c, conv, norm)
        self.d2, self.d1 = CliffBlock(6 * c, 2 * c, conv, norm), CliffBlock(3 * c, c, conv, norm)
        self.out = conv(c, 1, k=1)

    def forward(self, x):
        # avg pooling here since max pooling each part on its own would break the rotation behavior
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


def score(model, d):
    pred = predict(model, d["mag"], d["vel"]) > 0.5
    gt = d["mask"] > 0
    return pred, dice(pred, gt), hd95(pred, gt, d["res"])


# ---------------- model ----------------
cin = {"A": 1, "B": 2, "C": 4, "H": 4, "I": 1}
if args.group in ["D", "E"]:
    model = CliffordUNet3D(c=args.width or 6, norm=args.norm)
elif args.group in ["F", "G"]:
    model = CliffordUNet3D(c=args.width or 16, conv=SteerableCliffordConv3d, norm=args.norm)
else:
    model = UNet3D(cin[args.group], c=args.width or 16, matched=args.group in ["H", "I"])
model = model.to(dev)
nparams = sum(p.numel() for p in model.parameters())
note(f"model built, {nparams} trainable parameters")

# ---------------- train ----------------
t0 = time.time()
if not args.eval_only:
    train = [load(c) for c in train_cases]
    val = [load(c) for c in val_cases]
    note(f"loaded {len(train)} train, {len(val)} val cases")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    log = open(f"logs/{tag}.csv", "w")
    log.write("epoch,train_loss,val_dice,minutes\n")
    best = -1
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0
        for step in range(args.steps):
            x, y = sample_batch(train)
            logit = model(x)
            loss = loss_fn(logit, y)
            if args.lam > 0:
                # symmetry penalty, the prediction on the turned patch should match the turned prediction
                p_turned_input = torch.sigmoid(model(turn_batch(x)))
                p_turned_output = torch.rot90(torch.sigmoid(logit), 1, dims=(3, 4))
                loss = loss + args.lam * ((p_turned_input - p_turned_output) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            if ep == 1 and step == 0:
                note(f"first training step ok ({time.time() - t0:.1f} s in)")
        model.eval()
        vd = np.mean([score(model, d)[1] for d in val])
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
    train_mins = (time.time() - t0) / 60

# ---------------- test with the best checkpoint ----------------
model.load_state_dict(torch.load(f"checkpoints/{tag}.pt", map_location=dev))
model.eval()

if not args.eval_only:
    test = [load(c) for c in test_cases]
    rows = []
    for d in test:
        pred, dc, hd = score(model, d)
        rows.append([d["name"], dc, hd])
        print(f"test {d['name']}: dice {dc:.4f}  hd95 {hd:.1f} mm")
    with open(f"results/{tag}.csv", "w") as f:
        f.write(f"# params {nparams}, best val dice {best:.4f}, train minutes {train_mins:.1f}\n")
        f.write("case,dice,hd95_mm\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]:.4f},{r[2]:.2f}\n")

    # rotated test volumes. off-grid angles arent exact for any network, so this is a real test.
    # for the noaug runs none of these angles were seen in training
    with open(f"results/rot_{tag}.csv", "w") as f:
        f.write("case,angle,dice\n")
        for d in test:
            for ang in [float(a) for a in args.angles.split(",")]:
                mag_r, mask_r, vel_r = turn_any(d["mag"], d["mask"], d["vel"], ang)
                p = predict(model, mag_r, vel_r) > 0.5
                f.write(f"{d['name']},{ang:g},{dice(p, mask_r > 0):.4f}\n")
    note("rotation test done")

    # picture of the first test case, green = reference, red = prediction
    if test:
        d = test[0]
        pred = predict(model, d["mag"], d["vel"]) > 0.5
        z = d["mask"].sum(axis=(1, 2)).argmax()
        plt.figure(figsize=(5, 5))
        plt.imshow(d["mag"][z], cmap="gray")
        plt.contour(d["mask"][z], levels=[0.5], colors="g", linewidths=1)
        if pred[z].any():
            plt.contour(pred[z].astype(float), levels=[0.5], colors="r", linewidths=1)
        plt.title(f"group {args.group}{extra}, {d['name']} (green ref, red pred)")
        plt.axis("off")
        plt.savefig(f"figures/pred_{tag}.png", dpi=150, bbox_inches="tight")
    note(f"finished, mean test dice {np.nanmean([r[1] for r in rows]):.3f}, total {(time.time() - t0) / 60:.1f} min")

# extra test set, (i.e. like for your thing tom unrolled recons)  only this folds test patients so the model never saw them.
# files need the same keys as data/processed (mag, vel, mask, venc) and the same frame
if args.test_dir:
    names = [c for c in test_cases if os.path.exists(f"{args.test_dir}/{c}.npz")]
    out = os.path.basename(args.test_dir.rstrip("/"))
    with open(f"results/{out}_{tag}.csv", "w") as f:
        f.write("case,dice,hd95_mm\n")
        for c in names:
            d = load(c, args.test_dir)
            pred, dc, hd = score(model, d)
            f.write(f"{c},{dc:.4f},{hd:.2f}\n")
            print(f"{args.test_dir} {c}: dice {dc:.4f}  hd95 {hd:.1f} mm")
    note(f"tested {len(names)} cases from {args.test_dir}")
