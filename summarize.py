import glob
import re
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# pools every finished run. each case is averaged over seeds first, then mean +- SD over cases
# GE = the 10 GE cases (the philips case gets left out there)


def read_runs(pattern, rx):
    # returns {setting: {case: {seed: [numbers]}}}
    out = {}
    for f in glob.glob(pattern):
        m = re.match(rx, f)
        if not m:
            continue
        setting, seed = m.group(1), int(m.group(2))
        for line in open(f):
            if line[0] == "#" or line.startswith("case"):
                continue
            parts = line.strip().split(",")
            out.setdefault(setting, {}).setdefault(parts[0], {}).setdefault(seed, []).append([float(x) for x in parts[1:]])
    return out


def per_case(runs, setting, col, ge_only=True):
    # mean over seeds for each case
    vals = {}
    for case, seeds in runs.get(setting, {}).items():
        if ge_only and not case.startswith("GE"):
            continue
        vals[case] = np.mean([s[0][col] for s in seeds.values()])
    return vals


res = read_runs("results/group*.csv", r"results/group(.+)_fold\d+_seed(\d+)\.csv")
info = {}
for f in glob.glob("results/group*.csv"):
    m = re.match(r"results/group(.+)_fold\d+_seed\d+\.csv", f)
    first = open(f).readline()
    if m and first.startswith("# params"):
        bits = first.split(",")
        info.setdefault(m.group(1), []).append((int(bits[0].split()[-1]), float(bits[2].split()[-1])))

print("MAIN TABLE (dice all, dice GE, hd95 GE in mm)")
for s in sorted(res):
    d_all = list(per_case(res, s, 0, False).values())
    d_ge = list(per_case(res, s, 0).values())
    h_ge = list(per_case(res, s, 1).values())
    seeds = sorted({k for c in res[s].values() for k in c})
    params = info[s][0][0] if s in info else 0
    mins = np.mean([i[1] for i in info.get(s, [(0, 0)])])
    line = (f"{s:16s} cases {len(d_all):2d} seeds {len(seeds)}  dice {np.mean(d_all):.3f} ± {np.std(d_all):.3f}  "
            f"GE {np.mean(d_ge):.3f} ± {np.std(d_ge):.3f}  hd95 {np.nanmean(h_ge):.1f} ± {np.nanstd(h_ge):.1f}  "
            f"params {params}  {mins:.1f} min/fold")
    if len(seeds) > 1:
        # how much the GE mean moves between seeds
        per_seed = [np.mean([res[s][c][k][0][0] for c in res[s] if c.startswith("GE") and k in res[s][c]]) for k in seeds]
        line += "  seed means " + " ".join(f"{x:.3f}" for x in per_seed)
    print(line)

# paired tests on the GE cases, only printed if both settings are done
pairs = [("A", "C", "velocity in, plain U-Net"), ("I", "H", "velocity in, matched U-Net"),
         ("E", "D", "velocity in, plain clifford"), ("G", "F", "velocity in, steerable"),
         ("C", "H", "batch norm/relu/max pool vs matched"), ("H", "F", "only the conv layer changes"),
         ("C", "F", "best U-Net vs steerable"), ("D", "F", "plain vs steerable clifford"),
         ("F", "F_norm", "equivariant norm"), ("D", "D_norm", "equivariant norm, plain clifford"),
         ("C", "F_norm", "U-Net vs steerable, both normalized"), ("H_noaug", "F_noaug", "no augmentation"),
         ("C_noaug", "F_noaug", "no augmentation"), ("H_n2", "F_n2", "2 training patients"),
         ("H_n4", "F_n4", "4 training patients"), ("C_n2", "F_n2", "2 training patients"),
         ("C_n4", "F_n4", "4 training patients")]
print("\nPAIRED TESTS, GE dice (second minus first, wins for second, wilcoxon p)")
for a, b, why in pairs:
    da, db = per_case(res, a, 0), per_case(res, b, 0)
    common = sorted(set(da) & set(db))
    if len(common) < 5:
        continue
    diff = np.array([db[c] - da[c] for c in common])
    try:
        p = wilcoxon(diff).pvalue
    except ValueError:
        p = np.nan
    print(f"{a:>10s} -> {b:10s} {why:38s} diff {diff.mean():+.3f}  wins {(diff > 0).sum()}/{len(diff)}  p {p:.3f}")

# rotated test volumes
rot = read_runs("results/rot_group*.csv", r"results/rot_group(.+)_fold\d+_seed(\d+)\.csv")
print("\nROTATION TEST, mean GE dice at each in-plane angle")
curves = {}
for s in sorted(rot):
    by_angle = {}
    for case, seeds in rot[s].items():
        if not case.startswith("GE"):
            continue
        for rows in seeds.values():
            for ang, dc in rows:
                by_angle.setdefault(ang, {}).setdefault(case, []).append(dc)
    angs = sorted(by_angle)
    curves[s] = (angs, [np.mean([np.mean(v) for v in by_angle[a].values()]) for a in angs])
    print(f"{s:16s} " + "  ".join(f"{a:g}:{v:.3f}" for a, v in zip(*curves[s])))

show = ["C", "H", "F", "F_norm", "C_noaug", "H_noaug", "F_noaug", "H_noaug_lam0.1", "H_noaug_lam1"]
plt.figure(figsize=(6, 4))
for s in show:
    if s in curves:
        plt.plot(curves[s][0], curves[s][1], "o-" if "noaug" in s else "s--", label=s)
plt.xlabel("in-plane rotation (deg)")
plt.ylabel("mean GE dice")
plt.legend(fontsize=7)
plt.grid(alpha=0.3)
plt.savefig("figures/rotation_test.png", dpi=150, bbox_inches="tight")

# fewer training patients
print("\nDATA EFFICIENCY, mean GE dice vs training patients (all = 7 to 8)")
plt.figure(figsize=(5, 4))
for base in ["C", "H", "F"]:
    xs, ys = [], []
    for n, s in [(2, f"{base}_n2"), (4, f"{base}_n4"), (7.5, base)]:
        v = list(per_case(res, s, 0).values())
        if v:
            xs.append(n)
            ys.append(np.mean(v))
    if xs:
        print(f"{base}: " + "  ".join(f"{x:g}:{y:.3f}" for x, y in zip(xs, ys)))
        plt.plot(xs, ys, "o-", label=base)
plt.xlabel("training patients")
plt.ylabel("mean GE dice")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("figures/data_efficiency.png", dpi=150, bbox_inches="tight")

# extra test sets like toms recons (results/<folder>_group..csv)
extra = read_runs("results/*_group*.csv", r"results/(?!rot_)(.+_group.+)_fold\d+_seed(\d+)\.csv")
if extra:
    print("\nEXTRA TEST SETS (mean dice over every case found)")
    for s in sorted(extra):
        v = list(per_case(extra, s, 0, False).values())
        print(f"{s:30s} cases {len(v):2d}  dice {np.mean(v):.3f} ± {np.std(v):.3f}")
