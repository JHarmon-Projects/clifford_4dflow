import glob
import numpy as np

# pools every test case from every finished fold, one line per group
for g in "ABCDEFG":
    rows = []
    for f in sorted(glob.glob(f"results/group{g}_fold*_seed*.csv")):
        for line in open(f):
            if line[0] in "#cm":   # skip the comment, header and mean lines
                continue
            rows.append([float(x) for x in line.strip().split(",")[1:]])
    if not rows:
        continue
    r = np.array(rows)
    m, sd = np.nanmean(r, 0), np.nanstd(r, 0)
    print(f"group {g}: {len(r)} test cases, dice {m[0]:.3f} ± {sd[0]:.3f}, "
          f"hd95 {m[1]:.1f} ± {sd[1]:.1f} mm, rotation check {m[2]:.3f} ± {sd[2]:.3f}")
