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

# trains one group on one fold, tests it, then tests it again on rotated volumes
# run from the project folder like this:  python train.py --group A --fold 0
#
# the groups:
#   A = magnitude only, plain U-Net
#   B = magnitude + speed |v|, plain U-Net
#   C = magnitude + vx, vy, vz, plain U-Net
#   I = magnitude only, matched U-Net (no batch norm, silu, avg pooling, like the clifford nets)
#   H = magnitude + vx, vy, vz, matched U-Net
#   D = clifford U-Net, magnitude + velocity
#   E = clifford U-Net, magnitude only
#   F = steerable clifford U-Net, magnitude + velocity
#   G = steerable clifford U-Net, magnitude only
#
# extra options:
#   --noaug        no random flips or turns during training
#   --ntrain N     only use N of the training patients
#   --lam X        add the symmetry penalty with weight X
#   --norm         put the equivariant norm in the clifford nets
#   --relax X      relaxed steerable kernels (groups F, G): small learned direction dependent extras that break
#                  the symmetry, starting at 0, with penalty weight X on their size
#   --eval_only    dont train, just load the saved model (use with --test_dir)
#   --test_dir     folder of extra cases to test on, like toms recons

parser = argparse.ArgumentParser()
parser.add_argument("--group", default="A")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--steps", type=int, default=50)      # training steps per epoch
parser.add_argument("--batch", type=int, default=4)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--patch", type=int, default=32)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--fold", type=int, default=0)
parser.add_argument("--nfolds", type=int, default=4)
parser.add_argument("--width", type=int, default=0)       # 0 means use the normal width for that group
parser.add_argument("--vthr", type=float, default=0.05)   # velocity gets set to 0 where magnitude is below this
parser.add_argument("--noaug", action="store_true")
parser.add_argument("--ntrain", type=int, default=0)      # 0 means use all the training patients
parser.add_argument("--lam", type=float, default=0)
parser.add_argument("--norm", action="store_true")
parser.add_argument("--relax", type=float, default=0)
parser.add_argument("--angles", default="0,15,30,45,60,75,90")
parser.add_argument("--eval_only", action="store_true")
parser.add_argument("--test_dir", default="")
args = parser.parse_args()

# folders for all the outputs
for folder in ["logs", "checkpoints", "results", "figures"]:
    os.makedirs(folder, exist_ok=True)

torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)

if torch.cuda.is_available():
    dev = "cuda"
else:
    dev = "cpu"

P = args.patch

# name for this run. it has every setting in it so different runs never overwrite each other
extra = ""
if args.noaug:
    extra = extra + "_noaug"
if args.norm:
    extra = extra + "_norm"
if args.ntrain > 0:
    extra = extra + "_n" + str(args.ntrain)
if args.lam > 0:
    extra = extra + f"_lam{args.lam:g}"
if args.relax > 0:
    extra = extra + f"_relax{args.relax:g}"
if args.width > 0:
    extra = extra + "_w" + str(args.width)
tag = f"group{args.group}{extra}_fold{args.fold}_seed{args.seed}"

# if this run already finished, dont do it again
if os.path.exists(f"results/{tag}.csv") and not args.eval_only:
    print(tag, "already done, skipping")
    raise SystemExit


def note(msg):
    # prints a line with the time and also adds it to logs/progress.txt so i can check on runs
    line = f"[{datetime.now():%H:%M:%S}] {tag}: {msg}"
    print(line, flush=True)
    f = open("logs/progress.txt", "a")
    f.write(line + "\n")
    f.close()


if dev == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
else:
    gpu_name = "no GPU"
note(f"started on {dev} ({gpu_name})")


# ---------------- split the patients into folds ----------------
# every case is a test case in exactly one fold
PROC = "data/processed"
all_cases = []
for f in sorted(os.listdir(PROC)):
    if f.endswith(".npz"):
        all_cases.append(f[:-4])

folds = []
for i in range(args.nfolds):
    folds.append(all_cases[i::args.nfolds])   # every 4th case starting at i

test_cases = folds[args.fold]
next_fold = (args.fold + 1) % args.nfolds
val_cases = [folds[next_fold][0]]             # first case of the next fold is validation

train_cases = []
for c in all_cases:
    if c not in test_cases and c not in val_cases:
        train_cases.append(c)

if args.ntrain > 0:
    # pick the same random patients for every group and seed, so the small data runs line up
    pick_rng = np.random.default_rng(100 + args.fold)
    picked = pick_rng.choice(len(train_cases), args.ntrain, replace=False)
    picked = sorted(picked)
    smaller = []
    for i in picked:
        smaller.append(train_cases[i])
    train_cases = smaller

print("train", train_cases)
print("val", val_cases)
print("test", test_cases)
print("device", dev)


# ---------------- loading data ----------------
def load(name, folder=PROC):
    d = np.load(f"{folder}/{name}.npz")
    mag = d["mag"]
    vel = d["vel"] / d["venc"].max()    # velocity scaled by VENC
    vel = vel.astype(np.float32)
    mask = d["mask"].astype(np.float32)

    # velocity is just phase noise where theres almost no signal (air, lungs), so zero it there
    low = mag < args.vthr
    vel[:, low] = 0

    # warn if the threshold is eating a lot of the aorta
    aorta_lost = (low & (mask > 0)).sum()
    aorta_total = max(mask.sum(), 1)
    if aorta_lost / aorta_total > 0.05:
        print(f"  WARNING {name}: {100 * aorta_lost / aorta_total:.0f}% of aorta voxels are below the velocity threshold")

    # voxel size, for hd95 in mm
    f = open(f"data/raw/{name}/params.csv")
    params = next(csv.DictReader(f))
    f.close()
    res = float(params["resolution"].split(";")[0])

    # padded copies so a full 32 cube patch always fits (the thin direction can be under 32)
    pad = []
    for s in mag.shape:
        pad.append((0, max(0, P - s)))
    pmag = np.pad(mag, pad)
    pmask = np.pad(mask, pad)
    pvel = np.pad(vel, [(0, 0)] + pad)

    case = {}
    case["name"] = name
    case["mag"] = mag
    case["vel"] = vel
    case["mask"] = mask
    case["res"] = res
    case["pmag"] = pmag
    case["pmask"] = pmask
    case["pvel"] = pvel
    case["aorta"] = np.argwhere(pmask > 0)   # list of aorta voxel spots, for centering patches
    return case


def make_input(mag, vel, group):
    # builds the network input for each group
    if group == "A" or group == "I":
        x = mag[None]
    elif group == "B":
        speed = np.sqrt((vel ** 2).sum(0))
        x = np.stack([mag, speed])
    elif group == "C" or group == "H":
        x = np.concatenate([mag[None], vel])
    elif group == "E" or group == "G":
        # multivector with only the scalar part filled in
        x = np.zeros((8,) + mag.shape, np.float32)
        x[0] = mag
    else:
        # groups D and F: multivector with 8 parts per voxel, in the order (1, e1, e2, e12, e3, e13, e23, e123)
        # magnitude goes in the scalar, velocity in the 3 vector parts, everything else stays 0
        x = np.zeros((8,) + mag.shape, np.float32)
        x[0] = mag
        x[1] = vel[0]
        x[2] = vel[1]
        x[4] = vel[2]
    return x.astype(np.float32)


# ---------------- rotations and augmentation ----------------
def rot90(mag, mask, vel):
    # turn the volume 90 deg in the big plane (axes 1 and 2) and turn the velocity arrows with it
    mag = np.rot90(mag, 1, axes=(1, 2))
    mask = np.rot90(mask, 1, axes=(1, 2))
    vel = np.rot90(vel, 1, axes=(2, 3))
    # the arrows turn too: new v1 = -old v2, new v2 = old v1, v0 stays the same
    v0 = vel[0]
    v1 = -vel[2]
    v2 = vel[1]
    vel = np.stack([v0, v1, v2])
    return mag.copy(), mask.copy(), vel.copy()


def spin(a, angle):
    # rotates one 3D array in the big plane, with linear interpolation.
    # reshape=True lets the volume grow so nothing gets cut off at the corners
    return rotate(a, angle, axes=(1, 2), order=1, reshape=True)


def turn_any(mag, mask, vel, angle):
    # same idea as rot90 but for any angle. only in the big plane, since the slab is only 20-30 slices thick
    if angle == 0:
        return mag, mask, vel

    mag = spin(mag, angle)
    mask = spin(mask, angle)
    mask = (mask > 0.5).astype(np.float32)

    v0 = spin(vel[0], angle)
    v1 = spin(vel[1], angle)
    v2 = spin(vel[2], angle)

    # turn the arrows by the same angle (at 90 deg this matches rot90 above, checked)
    c = np.cos(np.deg2rad(angle))
    s = np.sin(np.deg2rad(angle))
    new_v1 = c * v1 - s * v2
    new_v2 = s * v1 + c * v2
    vel = np.stack([v0, new_v1, new_v2]).astype(np.float32)

    return mag.astype(np.float32), mask, vel


def augment(mag, vel, mask):
    if args.noaug:
        return mag.copy(), vel.copy(), mask.copy()

    # random flips along each axis. flipping an axis also flips the sign of that velocity part
    for ax in range(3):
        if rng.random() < 0.5:
            mag = np.flip(mag, ax)
            mask = np.flip(mask, ax)
            vel = np.flip(vel, ax + 1).copy()
            vel[ax] = -vel[ax]

    # random 90 deg turn half the time
    if rng.random() < 0.5:
        mag, mask, vel = rot90(mag, mask, vel)

    return mag.copy(), vel.copy(), mask.copy()


def sample_batch(data):
    xs = []
    ys = []
    for b in range(args.batch):
        # pick a random patient
        d = data[rng.integers(len(data))]
        shape = np.array(d["pmag"].shape)

        # 2/3 of patches are centered on the aorta, the rest can be anywhere
        if rng.random() < 0.67:
            center = d["aorta"][rng.integers(len(d["aorta"]))]
        else:
            center = np.array([rng.integers(shape[0]), rng.integers(shape[1]), rng.integers(shape[2])])

        # corner of the patch, kept inside the volume
        start = np.clip(center - P // 2, 0, shape - P)
        s0, s1, s2 = start[0], start[1], start[2]

        mag = d["pmag"][s0:s0 + P, s1:s1 + P, s2:s2 + P]
        vel = d["pvel"][:, s0:s0 + P, s1:s1 + P, s2:s2 + P]
        mask = d["pmask"][s0:s0 + P, s1:s1 + P, s2:s2 + P]

        mag, vel, mask = augment(mag, vel, mask)
        xs.append(make_input(mag, vel, args.group))
        ys.append(mask[None])

    x = torch.from_numpy(np.stack(xs)).to(dev)
    y = torch.from_numpy(np.stack(ys)).to(dev)
    return x, y


def turn_batch(x):
    # torch version of rot90 for a batch of input patches, used by the symmetry penalty
    x = torch.rot90(x, 1, dims=(3, 4)).clone()
    if args.group == "C" or args.group == "H":
        # channels are (mag, v0, v1, v2), so v1 and v2 are channels 2 and 3
        old_v1 = x[:, 2].clone()
        old_v2 = x[:, 3].clone()
        x[:, 2] = -old_v2
        x[:, 3] = old_v1
    elif args.group == "D" or args.group == "F":
        # multivector parts e2 and e3 are channels 2 and 4
        old_e2 = x[:, 2].clone()
        old_e3 = x[:, 4].clone()
        x[:, 2] = -old_e3
        x[:, 4] = old_e2
    return x


# ---------------- plain and matched 3D U-Nets (groups A, B, C, H, I) ----------------
def block(cin, cout, matched=False):
    if matched:
        # no batch norm and silu, to line up with the clifford blocks
        # (silu is x * sigmoid(x), which is what the clifford gate does to a plain number)
        return nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(cout, cout, 3, padding=1),
            nn.SiLU(),
        )
    else:
        return nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1),
            nn.BatchNorm3d(cout),
            nn.ReLU(),
            nn.Conv3d(cout, cout, 3, padding=1),
            nn.BatchNorm3d(cout),
            nn.ReLU(),
        )


class UNet3D(nn.Module):
    def __init__(self, cin, c=16, matched=False):
        super().__init__()
        self.matched = matched
        self.e1 = block(cin, c, matched)          # encoder level 1
        self.e2 = block(c, 2 * c, matched)        # encoder level 2
        self.b = block(2 * c, 4 * c, matched)     # bottom
        self.d2 = block(6 * c, 2 * c, matched)    # decoder level 2 (gets the skip from e2)
        self.d1 = block(3 * c, c, matched)        # decoder level 1 (gets the skip from e1)
        self.out = nn.Conv3d(c, 1, 1)

    def pool(self, x):
        if self.matched:
            return F.avg_pool3d(x, 2)
        else:
            return F.max_pool3d(x, 2)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        b = self.b(self.pool(e2))
        up2 = F.interpolate(b, scale_factor=2, mode="trilinear")
        d2 = self.d2(torch.cat([up2, e2], 1))
        up1 = F.interpolate(d2, scale_factor=2, mode="trilinear")
        d1 = self.d1(torch.cat([up1, e1], 1))
        return self.out(d1)


# ---------------- clifford layers ----------------
# NOTE: the math lines in the two conv layers below are the same as the intermediate report version,
# which passed the 10^-7 equivariance check on MSI. i only added comments here, didnt change them.

def blade_sign(a, b):
    # sign you get from reordering e1, e2, e3 when multiplying blade a by blade b
    # (blades are stored as bitmasks, like e1 = 001, e2 = 010, e12 = 011, e3 = 100)
    s = 0
    a = a >> 1
    while a:
        s = s + bin(a & b).count("1")
        a = a >> 1
    if s % 2 == 1:
        return -1.0
    else:
        return 1.0


def cayley_table():
    # T[b, a, c] = the sign when blade b times blade a gives blade c (and 0 otherwise)
    T = torch.zeros(8, 8, 8)
    for b in range(8):
        for a in range(8):
            c = a ^ b          # the blades multiply like XOR on the bits
            T[b, a, c] = blade_sign(b, a)
    return T


class CliffordConv3d(nn.Module):
    # every kernel weight is a full multivector, combined with the input using the geometric product
    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.cin = cin
        self.cout = cout
        self.k = k
        self.w = nn.Parameter(torch.randn(8, cout, cin, k, k, k) / np.sqrt(8 * cin * k ** 3))
        self.bias = nn.Parameter(torch.zeros(cout))   # bias only goes on the scalar part
        self.register_buffer("T", cayley_table())

    def forward(self, x):
        # turn the multivector weights into one big normal conv kernel using the cayley table,
        # so the conv does the geometric product for every voxel at once
        K = torch.einsum("bac,boixyz->ociaxyz", self.T, self.w)
        K = K.reshape(self.cout * 8, self.cin * 8, self.k, self.k, self.k)

        bias8 = torch.zeros(self.cout, 8, device=x.device)
        bias8[:, 0] = self.bias
        return F.conv3d(x, K, bias=bias8.flatten(), padding=self.k // 2)


GRADE = []
for i in range(8):
    GRADE.append(bin(i).count("1"))   # grade of each blade: 0 scalar, 1 vector, 2 bivector, 3 trivector


class SteerableCliffordConv3d(nn.Module):
    # clifford-steerable conv (Zhdanov et al. 2024), rewritten in pytorch from their jax code
    # the kernel at offset x is a(r) + b(r) x, which is the only thing an O(3) equivariant function of one vector
    # can make. on a 3x3x3 grid the distance r only takes 4 values, so a and b are just learned for each value.
    # then theres a geometric product where each grade path gets its own learned weight (their weighted cayley table)
    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.cin = cin
        self.cout = cout
        self.k = k

        # every offset in the k x k x k kernel, like (-1, -1, -1) up to (1, 1, 1)
        offsets = []
        for i in range(k):
            for j in range(k):
                for l in range(k):
                    offsets.append([i - k // 2, j - k // 2, l - k // 2])
        g = np.array(offsets, dtype=float) / max(k // 2, 1)

        # which distance shell each offset is on
        r2 = np.round((g ** 2).sum(1), 6)
        shells = np.unique(r2)
        shell_id = []
        for v in r2:
            shell_id.append(int(np.where(shells == v)[0][0]))
        self.register_buffer("shell_id", torch.tensor(shell_id))

        # each offset written as a vector multivector (axes 0, 1, 2 -> e1, e2, e3)
        vec = np.zeros((len(g), 8), np.float32)
        vec[:, 1] = g[:, 0]
        vec[:, 2] = g[:, 1]
        vec[:, 4] = g[:, 2]
        self.register_buffer("vec", torch.tensor(vec))

        self.register_buffer("T", cayley_table())

        # which (kernel grade, input grade, output grade) combos actually show up in the geometric product
        paths = torch.zeros(4, 4, 4, dtype=torch.bool)
        for b in range(8):
            for a in range(8):
                paths[GRADE[b], GRADE[a], GRADE[a ^ b]] = True
        self.register_buffer("paths", paths)
        self.register_buffer("gidx", torch.tensor(GRADE))

        n_shells = len(shells)
        self.a = nn.Parameter(torch.randn(cout, cin, n_shells) / np.sqrt(k ** 3))
        self.b = nn.Parameter(torch.randn(cout, cin, n_shells) / np.sqrt(k ** 3))

        # relaxed version: one extra a and b for every one of the k^3 offsets, so the kernel can depend on direction
        # and not just distance. they start at 0 so training starts from the exactly symmetric kernel
        self.relax = args.relax > 0
        if self.relax:
            self.da = nn.Parameter(torch.zeros(cout, cin, len(g)))
            self.db = nn.Parameter(torch.zeros(cout, cin, len(g)))
        self.w = nn.Parameter(torch.randn(cout, cin, int(paths.sum())) / np.sqrt(cin * 4))
        self.bias = nn.Parameter(torch.zeros(cout))   # bias only on the scalar part

    def forward(self, x):
        # step 1: the kernel multivector at every offset, a(r) in the scalar part + b(r) times the offset vector
        a = self.a[:, :, self.shell_id]
        b = self.b[:, :, self.shell_id]
        if self.relax:
            a = a + self.da    # these break the symmetry
            b = b + self.db
        kern = b[:, :, :, None] * self.vec[None, None]   # shape (out, in, offsets, 8)
        kern[..., 0] = kern[..., 0] + a

        # step 2: spread the learned grade path weights out to every blade combo
        wg = torch.zeros(self.cout, self.cin, 4, 4, 4, device=x.device)
        wg[:, :, self.paths] = self.w
        wb = wg[:, :, self.gidx][:, :, :, self.gidx][:, :, :, :, self.gidx]   # shape (out, in, 8, 8, 8)

        # step 3: weighted geometric product of the kernel with the input, written as one normal conv kernel
        W = torch.einsum("oipk,oikml,kml->olimp", kern, wb, self.T)
        W = W.reshape(self.cout * 8, self.cin * 8, self.k, self.k, self.k)

        bias8 = torch.zeros(self.cout, 8, device=x.device)
        bias8[:, 0] = self.bias
        return F.conv3d(x, W, bias=bias8.flatten(), padding=self.k // 2)


class MVNorm(nn.Module):
    # batch norm for multivectors. it only rescales each channel by its average size (all 8 parts together)
    # and doesnt subtract a mean, so turning the input doesnt change anything and equivariance is kept
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.gain = nn.Parameter(torch.ones(c))
        self.register_buffer("running", torch.ones(c))

    def forward(self, x):
        batch = x.shape[0]
        y = x.view(batch, self.c, 8, *x.shape[2:])   # (batch, channels, 8 parts, z, y, x)

        if self.training:
            size_sq = (y ** 2).sum(2)                    # squared size of each multivector
            ms = size_sq.mean(dim=(0, 2, 3, 4))          # average for each channel
            self.running = 0.9 * self.running + 0.1 * ms.detach()
        else:
            ms = self.running

        scale = self.gain / torch.sqrt(ms + 1e-5)
        y = y * scale.view(1, self.c, 1, 1, 1, 1)
        return y.view_as(x)


def mv_act(x, c):
    # activation: scale each multivector channel by a sigmoid of its scalar part, so the direction is kept
    batch = x.shape[0]
    x = x.view(batch, c, 8, *x.shape[2:])
    gate = torch.sigmoid(x[:, :, :1])
    x = x * gate
    return x.view(batch, c * 8, *x.shape[3:])


class CliffBlock(nn.Module):
    def __init__(self, cin, cout, conv=None, norm=False):
        super().__init__()
        if conv is None:
            conv = CliffordConv3d
        self.cout = cout
        self.c1 = conv(cin, cout)
        self.c2 = conv(cout, cout)
        if norm:
            self.n1 = MVNorm(cout)
            self.n2 = MVNorm(cout)
        else:
            self.n1 = nn.Identity()
            self.n2 = nn.Identity()

    def forward(self, x):
        x = self.c1(x)
        x = self.n1(x)
        x = mv_act(x, self.cout)
        x = self.c2(x)
        x = self.n2(x)
        x = mv_act(x, self.cout)
        return x


class CliffordUNet3D(nn.Module):
    def __init__(self, c=6, conv=None, norm=False):   # 6 channels keeps the plain clifford size close to the U-Net
        super().__init__()
        if conv is None:
            conv = CliffordConv3d
        self.e1 = CliffBlock(1, c, conv, norm)
        self.e2 = CliffBlock(c, 2 * c, conv, norm)
        self.b = CliffBlock(2 * c, 4 * c, conv, norm)
        self.d2 = CliffBlock(6 * c, 2 * c, conv, norm)
        self.d1 = CliffBlock(3 * c, c, conv, norm)
        self.out = conv(c, 1, k=1)

    def forward(self, x):
        # avg pooling here since max pooling each part on its own would break the rotation behavior
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool3d(e1, 2))
        b = self.b(F.avg_pool3d(e2, 2))
        up2 = F.interpolate(b, scale_factor=2, mode="trilinear")
        d2 = self.d2(torch.cat([up2, e2], 1))
        up1 = F.interpolate(d2, scale_factor=2, mode="trilinear")
        d1 = self.d1(torch.cat([up1, e1], 1))
        out = self.out(d1)
        return out[:, :1]   # the scalar part is the mask logit


# ---------------- loss and metrics ----------------
def loss_fn(logit, y):
    # cross entropy + soft dice
    p = torch.sigmoid(logit)
    soft_dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    bce = F.binary_cross_entropy_with_logits(logit, y)
    return bce + soft_dice


def predict(model, mag, vel):
    # whole volume at once, padded so each size divides by 4 for the two poolings
    x = make_input(mag, vel, args.group)
    shape = mag.shape
    pad = [(0, 0)]
    for s in shape:
        pad.append((0, (-s) % 4))
    x = np.pad(x, pad)
    with torch.no_grad():
        x = torch.from_numpy(x)[None].to(dev)
        p = torch.sigmoid(model(x))
        p = p[0, 0].cpu().numpy()
    return p[:shape[0], :shape[1], :shape[2]]   # cut the padding back off


def dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum() + 1e-8)


def hd95(a, b, res):
    # 95th percentile distance between the two mask surfaces, in mm
    if a.sum() == 0 or b.sum() == 0:
        return np.nan
    edge_a = a & ~binary_erosion(a)
    edge_b = b & ~binary_erosion(b)
    dist_a_to_b = distance_transform_edt(~b)[edge_a]
    dist_b_to_a = distance_transform_edt(~a)[edge_b]
    d = np.concatenate([dist_a_to_b, dist_b_to_a])
    return np.percentile(d, 95) * res


def score(model, d):
    pred = predict(model, d["mag"], d["vel"]) > 0.5
    gt = d["mask"] > 0
    return pred, dice(pred, gt), hd95(pred, gt, d["res"])


# ---------------- build the model ----------------
if args.group == "D" or args.group == "E":
    width = args.width if args.width > 0 else 6
    model = CliffordUNet3D(c=width, norm=args.norm)
elif args.group == "F" or args.group == "G":
    width = args.width if args.width > 0 else 16
    model = CliffordUNet3D(c=width, conv=SteerableCliffordConv3d, norm=args.norm)
else:
    n_inputs = {"A": 1, "B": 2, "C": 4, "H": 4, "I": 1}
    width = args.width if args.width > 0 else 16
    matched = (args.group == "H" or args.group == "I")
    model = UNet3D(n_inputs[args.group], c=width, matched=matched)

model = model.to(dev)
nparams = 0
for p in model.parameters():
    nparams = nparams + p.numel()
note(f"model built, {nparams} trainable parameters")


# ---------------- train ----------------
t0 = time.time()
if not args.eval_only:
    train = []
    for c in train_cases:
        train.append(load(c))
    val = []
    for c in val_cases:
        val.append(load(c))
    note(f"loaded {len(train)} train, {len(val)} val cases")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    log = open(f"logs/{tag}.csv", "w")
    log.write("epoch,train_loss,val_dice,minutes\n")
    best = -1

    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        for step in range(args.steps):
            x, y = sample_batch(train)
            logit = model(x)
            loss = loss_fn(logit, y)

            if args.lam > 0:
                # symmetry penalty: the prediction on the turned patch should match the turned prediction
                p_turned_input = torch.sigmoid(model(turn_batch(x)))
                p_turned_output = torch.rot90(torch.sigmoid(logit), 1, dims=(3, 4))
                penalty = ((p_turned_input - p_turned_output) ** 2).mean()
                loss = loss + args.lam * penalty

            if args.relax > 0:
                # keep the symmetry breaking extras small unless they really help
                relax_size = 0
                for m in model.modules():
                    if isinstance(m, SteerableCliffordConv3d):
                        relax_size = relax_size + (m.da ** 2).mean() + (m.db ** 2).mean()
                loss = loss + args.relax * relax_size

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss = total_loss + loss.item()

            if ep == 1 and step == 0:
                note(f"first training step ok ({time.time() - t0:.1f} s in)")

        # validation dice on the whole validation volume
        model.eval()
        val_dices = []
        for d in val:
            val_dices.append(score(model, d)[1])
        vd = np.mean(val_dices)

        mins = (time.time() - t0) / 60
        log.write(f"{ep},{total_loss / args.steps:.4f},{vd:.4f},{mins:.2f}\n")
        log.flush()
        print(f"epoch {ep}  loss {total_loss / args.steps:.4f}  val dice {vd:.4f}  {mins:.1f} min")

        # keep the epoch with the best validation dice
        if vd > best:
            best = vd
            torch.save(model.state_dict(), f"checkpoints/{tag}.pt")

        if ep == 1:
            note(f"epoch 1 done in {mins:.1f} min, whole run should take about {mins * args.epochs:.0f} min")
        elif ep % 10 == 0:
            note(f"epoch {ep}/{args.epochs}, val dice {vd:.3f}, best so far {best:.3f}, {mins:.1f} min in")

    log.close()
    train_mins = (time.time() - t0) / 60


# ---------------- test with the best checkpoint ----------------
model.load_state_dict(torch.load(f"checkpoints/{tag}.pt", map_location=dev))
model.eval()

if args.relax > 0:
    # how much symmetry the network chose to break: size of the extras vs size of the symmetric part
    extra_sq = 0
    sym_sq = 0
    for m in model.modules():
        if isinstance(m, SteerableCliffordConv3d):
            extra_sq = extra_sq + (m.da ** 2).sum().item() + (m.db ** 2).sum().item()
            sym_sq = sym_sq + (m.a[:, :, m.shell_id] ** 2).sum().item() + (m.b[:, :, m.shell_id] ** 2).sum().item()
    ratio = np.sqrt(extra_sq / sym_sq)
    note(f"symmetry breaking size (extras / symmetric part) = {ratio:.3f}")
    f = open(f"results/relax_{tag}.txt", "w")
    f.write(f"{ratio:.4f}\n")
    f.close()

if not args.eval_only:
    test = []
    for c in test_cases:
        test.append(load(c))

    # normal test
    rows = []
    for d in test:
        pred, dc, hd = score(model, d)
        rows.append([d["name"], dc, hd])
        print(f"test {d['name']}: dice {dc:.4f}  hd95 {hd:.1f} mm")

    f = open(f"results/{tag}.csv", "w")
    f.write(f"# params {nparams}, best val dice {best:.4f}, train minutes {train_mins:.1f}\n")
    f.write("case,dice,hd95_mm\n")
    for r in rows:
        f.write(f"{r[0]},{r[1]:.4f},{r[2]:.2f}\n")
    f.close()

    # rotated test volumes. the in between angles arent exact for any network, so this is a real test.
    # for the noaug runs, none of these turns were seen in training
    angles = []
    for a in args.angles.split(","):
        angles.append(float(a))

    f = open(f"results/rot_{tag}.csv", "w")
    f.write("case,angle,dice\n")
    for d in test:
        for ang in angles:
            mag_r, mask_r, vel_r = turn_any(d["mag"], d["mask"], d["vel"], ang)
            p = predict(model, mag_r, vel_r) > 0.5
            f.write(f"{d['name']},{ang:g},{dice(p, mask_r > 0):.4f}\n")
    f.close()
    note("rotation test done")

    # picture of the first test case, green = reference mask, red = prediction
    if len(test) > 0:
        d = test[0]
        pred = predict(model, d["mag"], d["vel"]) > 0.5
        z = d["mask"].sum(axis=(1, 2)).argmax()    # slice with the most aorta
        plt.figure(figsize=(5, 5))
        plt.imshow(d["mag"][z], cmap="gray")
        plt.contour(d["mask"][z], levels=[0.5], colors="g", linewidths=1)
        if pred[z].any():
            plt.contour(pred[z].astype(float), levels=[0.5], colors="r", linewidths=1)
        plt.title(f"group {args.group}{extra}, {d['name']} (green ref, red pred)")
        plt.axis("off")
        plt.savefig(f"figures/pred_{tag}.png", dpi=150, bbox_inches="tight")

    test_dices = []
    for r in rows:
        test_dices.append(r[1])
    note(f"finished, mean test dice {np.nanmean(test_dices):.3f}, total {(time.time() - t0) / 60:.1f} min")


# ---------------- extra test set (like toms unrolled recons) ----------------
# only this folds test patients, so the model never trained on them.
# the files need the same keys as data/processed (mag, vel, mask, venc) at the same frame
if args.test_dir != "":
    names = []
    for c in test_cases:
        if os.path.exists(f"{args.test_dir}/{c}.npz"):
            names.append(c)

    folder_name = os.path.basename(args.test_dir.rstrip("/"))
    f = open(f"results/{folder_name}_{tag}.csv", "w")
    f.write("case,dice,hd95_mm\n")
    for c in names:
        d = load(c, args.test_dir)
        pred, dc, hd = score(model, d)
        f.write(f"{c},{dc:.4f},{hd:.2f}\n")
        print(f"{args.test_dir} {c}: dice {dc:.4f}  hd95 {hd:.1f} mm")
    f.close()
    note(f"tested {len(names)} cases from {args.test_dir}")
