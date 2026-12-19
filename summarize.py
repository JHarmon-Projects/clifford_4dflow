import glob
import re
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# goes through every finished run and prints the tables for the report
# each case gets averaged over seeds first, then its mean +/- SD over cases
# GE = the 10 GE cases only (the philips case is left out there)


def read_runs(pattern, name_pattern):
    # reads every csv that matches and returns runs[setting][case][seed] = list of rows (each row a list of numbers)
    runs = {}
    for path in glob.glob(pattern):
        m = re.match(name_pattern, path)
        if m is None:
            continue
        setting = m.group(1)
        seed = int(m.group(2))

        f = open(path)
        lines = f.readlines()
        f.close()

        for line in lines:
            if line.startswith("#") or line.startswith("case"):
                continue
            parts = line.strip().split(",")
            case = parts[0]
            numbers = []
            for x in parts[1:]:
                numbers.append(float(x))

            if setting not in runs:
                runs[setting] = {}
            if case not in runs[setting]:
                runs[setting][case] = {}
            if seed not in runs[setting][case]:
                runs[setting][case][seed] = []
            runs[setting][case][seed].append(numbers)
    return runs


def per_case(runs, setting, col, ge_only=True):
    # one number per case for this setting, averaged over the seeds. col 0 = dice, col 1 = hd95
    out = {}
    if setting not in runs:
        return out
    for case in runs[setting]:
        if ge_only and not case.startswith("GE"):
            continue
        seed_values = []
        for seed in runs[setting][case]:
            seed_values.append(runs[setting][case][seed][0][col])
        out[case] = np.mean(seed_values)
    return out


# teh main table
res = read_runs("results/group*.csv", r"results/group(.+)_fold\d+_seed(\d+)\.csv")

# parameter count and training minutes, from the first line of each results file to later be used for computational efficacy
info = {}
for path in glob.glob("results/group*.csv"):
    m = re.match(r"results/group(.+)_fold\d+_seed\d+\.csv", path)
    if m is None:
        continue
    f = open(path)
    first = f.readline()
    f.close()
    if first.startswith("# params"):
        bits = first.split(",")
        params = int(bits[0].split()[-1])
        minutes = float(bits[2].split()[-1])
        setting = m.group(1)
        if setting not in info:
            info[setting] = []
        info[setting].append((params, minutes))

print("MAIN TABLE (dice all, dice GE, hd95 GE in mm, dice on the one philips case)")
for s in sorted(res):
    d_all = list(per_case(res, s, 0, False).values())
    philips = per_case(res, s, 0, False).get("Philips_P005", np.nan)
    d_ge = list(per_case(res, s, 0).values())
    h_ge = list(per_case(res, s, 1).values())

    seeds = set()
    for case in res[s]:
        for seed in res[s][case]:
            seeds.add(seed)
    seeds = sorted(seeds)

    if s in info:
        params = info[s][0][0]
        mins = np.mean([x[1] for x in info[s]])
    else:
        params = 0
        mins = 0.0

    line = (f"{s:16s} cases {len(d_all):2d} seeds {len(seeds)}  dice {np.mean(d_all):.3f} ± {np.std(d_all):.3f}  "
            f"GE {np.mean(d_ge):.3f} ± {np.std(d_ge):.3f}  hd95 {np.nanmean(h_ge):.1f} ± {np.nanstd(h_ge):.1f}  "
            f"philips {philips:.3f}  params {params}  {mins:.1f} min/fold")

    if len(seeds) > 1:
        # how much the GE mean moves from seed to seed
        seed_means = []
        for seed in seeds:
            vals = []
            for case in res[s]:
                if case.startswith("GE") and seed in res[s][case]:
                    vals.append(res[s][case][seed][0][0])
            seed_means.append(np.mean(vals))
        line = line + "  seed means " + " ".join(f"{x:.3f}" for x in seed_means)
    print(line)


# paired tests on the GE cases
pairs = [("A", "C", "velocity in, plain U-Net"),
         ("I", "H", "velocity in, matched U-Net"),
         ("E", "D", "velocity in, plain clifford"),
         ("G", "F", "velocity in, steerable"),
         ("B", "C", "direction on top of speed"),
         ("C", "H", "batch norm/relu/max pool vs matched"),
         ("H", "F", "only the conv layer changes"),
         ("C", "F", "best U-Net vs steerable"),
         ("D", "F", "plain vs steerable clifford"),
         ("F", "F_norm", "equivariant norm"),
         ("D", "D_norm", "equivariant norm, plain clifford"),
         ("C", "F_norm", "U-Net vs steerable, both normalized"),
         ("H_noaug", "F_noaug", "no augmentation"),
         ("C_noaug", "F_noaug", "no augmentation"),
         ("H_n2", "F_n2", "2 training patients"),
         ("C_n2", "F_n2", "2 training patients"),
         ("D_norm", "C", "normalized plain clifford vs U-Net"),
         ("D_norm", "H", "normalized plain clifford vs matched"),
         ("D_norm", "F", "plain vs steerable, normalized plain"),
         ("F", "F_relax1", "relaxed steerable vs exact steerable"),
         ("F_relax1", "C", "relaxed steerable vs U-Net"),
         ("F_relax1", "H", "relaxed steerable vs matched U-Net"),
         ("F_relax1", "D_norm", "relaxed steerable vs plain clifford"),
         ("H_noaug", "H_noaug_lam1", "soft symmetry penalty, matched U-Net"),
         ("C", "C_w28", "plain U-Net, about 3x the parameters"),
         ("H", "H_w28", "matched U-Net, about 3x the parameters"),
         ("C_w28", "F_relax1", "relaxed steerable vs U-Net, same size"),
         ("H_w28", "F_relax1", "relaxed steerable vs matched U-Net, same size")]

print("\nPAIRED TESTS, GE dice (second minus first, wins for second, wilcoxon p)")
for a, b, why in pairs:
    da = per_case(res, a, 0)
    db = per_case(res, b, 0)
    common = sorted(set(da) & set(db))
    if len(common) < 5:
        continue   # skip a pair if either group is missing runs, since the wilcoxon test needs at least 5 shared patients
    diff = []
    for c in common:
        diff.append(db[c] - da[c])
    diff = np.array(diff)
    try:
        p = wilcoxon(diff).pvalue
    except ValueError:
        p = np.nan
    print(f"{a:>10s} -> {b:10s} {why:38s} diff {diff.mean():+.3f}  wins {(diff > 0).sum()}/{len(diff)}  p {p:.3f}")


#  rotated test volumes 
rot = read_runs("results/rot_group*.csv", r"results/rot_group(.+)_fold\d+_seed(\d+)\.csv")
print("\nROTATION TEST, mean GE dice at each in-plane angle")
curves = {}
for s in sorted(rot):
    # by_angle[angle][case] = list of dice values (one per seed)
    by_angle = {}
    for case in rot[s]:
        if not case.startswith("GE"):
            continue
        for seed in rot[s][case]:
            for row in rot[s][case][seed]:
                ang = row[0]
                dc = row[1]
                if ang not in by_angle:
                    by_angle[ang] = {}
                if case not in by_angle[ang]:
                    by_angle[ang][case] = []
                by_angle[ang][case].append(dc)

    angs = sorted(by_angle)
    means = []
    for a in angs:
        case_means = []
        for case in by_angle[a]:
            case_means.append(np.mean(by_angle[a][case]))
        means.append(np.mean(case_means))
    curves[s] = (angs, means)
    print(f"{s:16s} " + "  ".join(f"{a:g}:{v:.3f}" for a, v in zip(angs, means)))

show = ["C", "H", "F", "F_relax1", "C_noaug", "H_noaug", "F_noaug", "H_noaug_lam1"]
plt.figure(figsize=(6, 4))
for s in show:
    if s in curves:
        if "noaug" in s:
            style = "o-"
        else:
            style = "s--"
        plt.plot(curves[s][0], curves[s][1], style, label=s)
plt.xlabel("in-plane rotation (deg)")
plt.ylabel("mean GE dice")
plt.legend(fontsize=7)
plt.grid(alpha=0.3)
plt.savefig("figures/rotation_test.png", dpi=150, bbox_inches="tight")


# fewer training patients
print("\nDATA EFFICIENCY, mean GE dice vs training patients (all = 7 to 8)")
plt.figure(figsize=(5, 4))
for base in ["C", "H", "F"]:
    xs = []
    ys = []
    for n, s in [(2, base + "_n2"), (4, base + "_n4"), (7.5, base)]:
        v = list(per_case(res, s, 0).values())
        if len(v) > 0:
            xs.append(n)
            ys.append(np.mean(v))
    if len(xs) > 0:
        print(f"{base}: " + "  ".join(f"{x:g}:{y:.3f}" for x, y in zip(xs, ys)))
        plt.plot(xs, ys, "o-", label=base)
plt.xlabel("training patients")
plt.ylabel("mean GE dice")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("figures/data_efficiency.png", dpi=150, bbox_inches="tight")


# extra test sets like the unrolled reconstructions (results/<folder>_group...csv)
extra = read_runs("results/*_group*.csv", r"results/(?!rot_)(.+_group.+)_fold\d+_seed(\d+)\.csv")
if len(extra) > 0:
    print("\nEXTRA TEST SETS (mean dice over every case found)")
    for s in sorted(extra):
        if s.startswith("recon_R10"):
            continue   # an early set of reconstruction files with a mislabeled rate, replaced by the 5x / 10x / 20x set
        v = list(per_case(extra, s, 0, False).values())
        print(f"{s:30s} cases {len(v):2d}  dice {np.mean(v):.3f} ± {np.std(v):.3f}")


# unrolled reconstructions, 5x,  10x,  20x vs fully sampled to compare reductions
# compares each model on the recons with the same model with seed 0 on the same cases fully sampled
rates = ["5x", "10x", "20x"]
models = ["C", "D_norm", "H", "F", "F_relax1"]
found_any = False
for s in models:
    for r in rates:
        if "recon_" + r + "_group" + s in extra:
            found_any = True

if found_any:
    print("\nRECONSTRUCTION TEST, dice on the unrolled reconstructions (seed 0 models, same cases fully sampled for comparison)")
    print("           full     5x (change, worse)       10x (change, worse)      20x (change, worse)")
    plt.figure(figsize=(5, 4))
    for s in models:
        # fully sampled dice from seed 0 so it matches the recon runs
        full = {}
        if s in res:
            for case in res[s]:
                if 0 in res[s][case]:
                    full[case] = res[s][case][0][0][0]

        xs = []
        ys = []
        line = f"{s:10s}"
        for i in range(len(rates)):
            key = "recon_" + rates[i] + "_group" + s
            if key not in extra:
                continue
            rec = per_case(extra, key, 0, False)
            cases = []
            for c in sorted(rec):
                if c in full:
                    cases.append(c)
            if len(cases) == 0:
                continue
            if len(xs) == 0:
                full_mean = np.mean([full[c] for c in cases])
                line = line + f" {full_mean:.3f}"
                xs.append(0)
                ys.append(full_mean)
            change = []
            for c in cases:
                change.append(rec[c] - full[c])
            change = np.array(change)
            rec_mean = np.mean([rec[c] for c in cases])
            line = line + f"   {rec_mean:.3f} ({change.mean():+.3f}, {(change < 0).sum()}/{len(change)})"
            xs.append(i + 1)
            ys.append(rec_mean)
        if len(xs) > 0:
            print(line)
            plt.plot(xs, ys, "o-", label=s)
    plt.xticks([0, 1, 2, 3], ["full", "5x", "10x", "20x"])
    plt.xlabel("acceleration")
    plt.ylabel("mean dice (6 GE cases)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("figures/recon_dice.png", dpi=150, bbox_inches="tight")

    # reconstruction quality vs the fully sampled data, from the checks.csv files made by convert_recon.py.
    # these are in the data folder, which isnt in the repo, so this part only prints when the data is there. instuctions are in the readme. 
    for r in rates:
        path = "data/recon_" + r + "/checks.csv"
        if not glob.glob(path):
            continue
        f = open(path)
        lines = f.readlines()[1:]
        f.close()
        mc = []
        ve = []
        vc = []
        for l in lines:
            parts = l.strip().split(",")
            if len(parts) < 7:
                continue
            mc.append(float(parts[5]))
            ve.append(float(parts[6]))
            if len(parts) >= 10:
                vc = vc + [float(x) for x in parts[7:10]]
        line = f"{r:4s} recon vs fully sampled in the aorta: magnitude corr {min(mc):.3f} to {max(mc):.3f}, velocity error {min(ve):.1f} to {max(ve):.1f} cm/s"
        if len(vc) > 0:
            line = line + f", velocity corr {min(vc):.2f} to {max(vc):.2f}"
        print(line)


# how much symmetry the relaxed steerable runs chose to break (results/relax_<run>.txt) for the relaxed rins. 
relax_files = sorted(glob.glob("results/relax_*.txt"))
if len(relax_files) > 0:
    print("\nRELAXED STEERABLE, symmetry breaking size (extras / symmetric part) per fold")
    for path in relax_files:
        f = open(path)
        print(path[len("results/relax_"):-4], f.read().strip())
        f.close()
