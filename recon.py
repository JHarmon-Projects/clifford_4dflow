import os
import sys
import csv
import glob
import numpy as np
import h5py
import matplotlib.pyplot as plt

# k-space -> coil combined images -> magnitude + velocity at peak systole -> data/processed/<case>.npz
# on the mac:  python recon.py            (all cases)
#              python recon.py GE_P001    (one test case)
# peak systole is now picked WITHOUT the mask (the old way leaked the label into the input)
# the old mask-based frame is still saved, only so we can say how often the two agree

RAW = "data/raw"
OUT = "data/processed"
FIG = "figures"
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)


def read_params(case_dir):
    with open(os.path.join(case_dir, "params.csv")) as f:
        return next(csv.DictReader(f))


def load_complex(path, key, t=None):
    with h5py.File(path, "r") as h:
        d = h[key][:, t] if t is not None else h[key][()]
    return (d["real"] + 1j * d["imag"]).astype(np.complex64)


def k2i(k):
    # centered orthonormal ifft, same as the challenge utils
    ax = (-3, -2, -1)
    return np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(k, axes=ax), axes=ax, norm="ortho"), axes=ax)


def velocity_axes(p, shape):
    # FOV and spatial_order are listed (FE, PE, SPE), backwards from the array (SPE, PE, FE)
    labels = p["spatial_order"].split(";")
    fov = [float(x) for x in p["FOV"].split(";")]
    res = [float(x) for x in p["resolution"].split(";")]
    lab_axis = {}
    for i, lab in enumerate(labels):
        ax = 2 - i
        n = round(fov[i] / res[i])
        if n != shape[ax]:
            print("  WARNING size mismatch for", lab, n, "vs array", shape[ax])
        lab_axis[lab] = ax
    # match each velocity encode to the axis with the same letters, flip the sign if its written backwards
    out = []
    for e in p["venc_order"].split(";"):
        for lab, ax in lab_axis.items():
            if set(e) == set(lab):
                out.append((ax, 1.0 if e == lab else -1.0))
    return out


def recon_case(name):
    case_dir = os.path.join(RAW, name)
    p = read_params(case_dir)
    venc = [float(x) for x in p["VENC"].split(";")]
    S = load_complex(os.path.join(case_dir, "coilmap.mat"), "coilmap")
    with h5py.File(os.path.join(case_dir, "segmask.mat"), "r") as h:
        mask = h["segmask"][()] > 0
    with h5py.File(os.path.join(case_dir, "kdata_full.mat"), "r") as h:
        nt = h["kdata_full"].shape[1]
    vaxes = velocity_axes(p, mask.shape)
    denom = np.sum(np.abs(S) ** 2, axis=0) + 1e-8

    best = None
    mask_scores = []
    for t in range(nt):
        k = load_complex(os.path.join(case_dir, "kdata_full.mat"), "kdata_full", t)  # (4, coils, SPE, PE, FE)
        img = np.sum(k2i(k) * np.conj(S)[None], axis=1) / denom                      # (4, SPE, PE, FE)
        vel = np.zeros((3,) + mask.shape, np.float32)
        for v in range(3):
            phase_v = np.angle(img[v + 1] * np.conj(img[0]))
            ax, sign = vaxes[v]
            vel[ax] = sign * phase_v / np.pi * venc[v]
        mag = np.abs(img).mean(0)
        speed = np.sqrt((vel ** 2).sum(0))

        # no mask: look at voxels with real signal (skips the phase noise in air)
        # and take the speed of the fastest 1%, which is basically the aorta at systole
        body = mag > 0.1 * np.percentile(mag, 99)
        score = np.percentile(speed[body], 99)
        mask_scores.append(speed[mask].mean())   # old way, just to compare
        if best is None or score > best[0]:
            best = (score, t, mag, vel)
        print(f"  {name} frame {t}: top 1% speed {score:.1f} cm/s, mean speed in mask {mask_scores[-1]:.1f}")

    score, t, mag, vel = best
    t_old = int(np.argmax(mask_scores))
    mag = mag / np.percentile(mag, 99)
    np.savez_compressed(os.path.join(OUT, name + ".npz"), mag=mag.astype(np.float32), vel=vel,
                        mask=mask, frame=t, frame_mask=t_old, venc=np.array(venc))
    print(f"{name}: peak systole frame {t} (mask-based way picked {t_old}), saved")
    with open(os.path.join(OUT, "frames.csv"), "a") as f:
        f.write(f"{name},{t},{t_old},{nt}\n")

    # quick check figure, slice with the most aorta
    z = mask.sum(axis=(1, 2)).argmax()
    sp = np.sqrt((vel ** 2).sum(0))
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    ax[0].imshow(mag[z], cmap="gray")
    ax[1].imshow(sp[z], cmap="jet", vmin=0, vmax=max(venc))
    for a in ax:
        a.contour(mask[z].astype(float), levels=[0.5], colors="w", linewidths=0.8)
        a.axis("off")
    ax[0].set_title(f"{name} magnitude, frame {t}")
    ax[1].set_title("speed |v| (cm/s)")
    fig.savefig(os.path.join(FIG, f"recon_{name}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


cases = sys.argv[1:] if len(sys.argv) > 1 else sorted(os.path.basename(c) for c in glob.glob(RAW + "/*"))
with open(os.path.join(OUT, "frames.csv"), "w") as f:
    f.write("case,frame_new,frame_mask,n_frames\n")
for c in cases:
    recon_case(c)
