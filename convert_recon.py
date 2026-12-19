import os
import sys
import glob
import numpy as np
import h5py

# turns toms unrolled recons into the same npz format as data/processed, at the same peak systole frame,
# so our trained models can segment them
# run from the project folder:   python convert_recon.py <folder with P0xx_recon.npy> <output name>
#   like:  python convert_recon.py recon_5x_raw/reconstructions_5x recon_5x     ->  data/recon_5x/
# the unrolled reconstruction outputs are float32 [4, 14 frames, SPE, PE, FE], channel 0 magnitude and channels 1-3 velocity in cm/s.
# the velocity is already on the image axes with the first one flipped, so our velocity = (-ch1, ch2, ch3).
# found by checking each channel against our fully sampled velocity inside the aorta (corr about -0.99, +0.99, +0.99)

TOM = sys.argv[1]
OUT = "data/" + sys.argv[2]
os.makedirs(OUT, exist_ok=True)

# our case name -> toms name, for the ones that dont match by the number at the end.
# toms P001-P010 are our GE cases, his P011 (which he didnt reconstruct) is our philips case
name_map = {"Philips_P005": "P011"}


rows = []
for f in sorted(glob.glob("data/processed/*.npz")):
    case = os.path.basename(f)[:-4]
    if case in name_map:
        tom = name_map[case]
    else:
        tom = case.split("_")[-1]      # GE_P003 -> P003

    path = f"{TOM}/{tom}_recon.npy"
    if not os.path.exists(path):
        print(f"{case}: no {path}, skipped")
        continue

    d = np.load(f)
    t = int(d["frame"])
    rec = np.load(path, mmap_mode="r")
    if t >= rec.shape[1]:
        print(f"{case}: peak frame {t} is past toms {rec.shape[1]} frames, skipped")
        continue

    img = np.array(rec[:, t])    # (4, SPE, PE, FE) at our peak frame

    # sum |S|^2, so the magnitude is weighted the same way as ours (phase and velocity dont change)
    h = h5py.File(f"data/raw/{case}/coilmap.mat", "r")
    S = h["coilmap"][()]
    h.close()
    S = S["real"] + 1j * S["imag"]
    denom = np.sum(np.abs(S) ** 2, axis=0) + 1e-8

    vel = np.zeros((3,) + d["mask"].shape, np.float32)
    mag = img[0] / denom
    vel[0] = -img[1]
    vel[1] = img[2]
    vel[2] = img[3]

    mag = mag / np.percentile(mag, 99)

    # toms ffts shift a little differently, which can move odd sized axes by one voxel.
    # try the small shifts and keep whichever lines up best with our fully sampled magnitude
    best_r = None
    best_s0 = 0
    best_s1 = 0
    for s0 in [-1, 0, 1]:
        for s1 in [-1, 0, 1]:
            shifted = np.roll(mag, (s0, s1), axis=(0, 1))
            r = np.corrcoef(shifted.ravel(), d["mag"].ravel())[0, 1]
            if best_r is None or r > best_r:
                best_r = r
                best_s0 = s0
                best_s1 = s1
    mag = np.roll(mag, (best_s0, best_s1), axis=(0, 1))
    vel = np.roll(vel, (best_s0, best_s1), axis=(1, 2))

    # how close the recon is to the fully sampled data at this frame, inside the aorta (goes in checks.csv, used in the report)
    m = d["mask"] > 0
    vel_err = np.abs(vel - d["vel"])[:, m].mean()
    vcorr = []
    for k in range(3):
        vcorr.append(np.corrcoef(vel[k][m], d["vel"][k][m])[0, 1])

    np.savez_compressed(f"{OUT}/{case}.npz", mag=mag.astype(np.float32), vel=vel, mask=d["mask"],
                        frame=t, venc=d["venc"])
    print(f"{case} (tom {tom}): frame {t}, shift ({best_s0},{best_s1}), magnitude corr {best_r:.3f}, "
          f"velocity error in aorta {vel_err:.1f} cm/s, velocity corr in aorta {vcorr[0]:.2f} {vcorr[1]:.2f} {vcorr[2]:.2f}")
    rows.append(f"{case},{tom},{t},{best_s0},{best_s1},{best_r:.4f},{vel_err:.2f},{vcorr[0]:.3f},{vcorr[1]:.3f},{vcorr[2]:.3f}")

f = open(f"{OUT}/checks.csv", "w")
f.write("case,tom_name,frame,shift0,shift1,mag_corr,vel_err_cm_s,vcorr0,vcorr1,vcorr2\n")
f.write("\n".join(rows) + "\n")
f.close()
print(f"saved {len(rows)} cases to {OUT}")
