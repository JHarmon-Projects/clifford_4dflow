import os
import sys
import csv
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# k-space -> coil combined images -> magnitude + velocity at peak systole -> data/processed/<case>.npz
# run from the project folder:
#   python recon.py            (all cases)
#   python recon.py GE_P001    (one case)
# peak systole is picked WITHOUT the mask (the old way leaked the label into the input)
# the old mask-based frame is still saved, only so we can say how often the two agree

RAW = "data/raw"
OUT = "data/processed"
FIG = "figures"
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)


def read_params(case_dir):
    f = open(os.path.join(case_dir, "params.csv"))
    params = next(csv.DictReader(f))
    f.close()
    return params


def load_complex(path, key, t=None):
    # reads a complex array from the .mat file. if t is given, only that time frame is read
    h = h5py.File(path, "r")
    if t is None:
        d = h[key][()]
    else:
        d = h[key][:, t]
    h.close()
    return (d["real"] + 1j * d["imag"]).astype(np.complex64)


def k2i(k):
    # centered orthonormal ifft over the last 3 axes, same as the challenge utils
    ax = (-3, -2, -1)
    k = np.fft.ifftshift(k, axes=ax)
    img = np.fft.ifftn(k, axes=ax, norm="ortho")
    img = np.fft.fftshift(img, axes=ax)
    return img


def velocity_axes(p, shape):
    # FOV and spatial_order are listed (FE, PE, SPE), backwards from the array (SPE, PE, FE)
    labels = p["spatial_order"].split(";")
    fov = []
    for x in p["FOV"].split(";"):
        fov.append(float(x))
    res = []
    for x in p["resolution"].split(";"):
        res.append(float(x))

    lab_axis = {}
    for i in range(len(labels)):
        ax = 2 - i
        n = round(fov[i] / res[i])
        if n != shape[ax]:
            print("  WARNING size mismatch for", labels[i], n, "vs array", shape[ax])
        lab_axis[labels[i]] = ax

    # match each velocity encode to the axis with the same letters, flip the sign if its written backwards
    out = []
    for e in p["venc_order"].split(";"):
        for lab in lab_axis:
            if set(e) == set(lab):
                if e == lab:
                    out.append((lab_axis[lab], 1.0))
                else:
                    out.append((lab_axis[lab], -1.0))
    return out


def recon_case(name):
    case_dir = os.path.join(RAW, name)
    p = read_params(case_dir)
    venc = []
    for x in p["VENC"].split(";"):
        venc.append(float(x))

    S = load_complex(os.path.join(case_dir, "coilmap.mat"), "coilmap")

    h = h5py.File(os.path.join(case_dir, "segmask.mat"), "r")
    mask = h["segmask"][()] > 0
    h.close()

    h = h5py.File(os.path.join(case_dir, "kdata_full.mat"), "r")
    nt = h["kdata_full"].shape[1]
    h.close()

    vaxes = velocity_axes(p, mask.shape)
    denom = np.sum(np.abs(S) ** 2, axis=0) + 1e-8

    best_score = None
    best_t = 0
    best_mag = None
    best_vel = None
    mask_scores = []

    for t in range(nt):
        # one time frame at a time so it fits in laptop memory
        k = load_complex(os.path.join(case_dir, "kdata_full.mat"), "kdata_full", t)   # (4, coils, SPE, PE, FE)
        img = np.sum(k2i(k) * np.conj(S)[None], axis=1) / denom                       # (4, SPE, PE, FE)

        # velocity from the phase difference of each encoding with the reference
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

        if best_score is None or score > best_score:
            best_score = score
            best_t = t
            best_mag = mag
            best_vel = vel
        print(f"  {name} frame {t}: top 1% speed {score:.1f} cm/s, mean speed in mask {mask_scores[-1]:.1f}")

    t = best_t
    vel = best_vel
    t_old = int(np.argmax(mask_scores))
    mag = best_mag / np.percentile(best_mag, 99)

    np.savez_compressed(os.path.join(OUT, name + ".npz"), mag=mag.astype(np.float32), vel=vel,
                        mask=mask, frame=t, frame_mask=t_old, venc=np.array(venc))
    print(f"{name}: peak systole frame {t} (mask-based way picked {t_old}), saved")

    f = open(os.path.join(OUT, "frames.csv"), "a")
    f.write(f"{name},{t},{t_old},{nt}\n")
    f.close()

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


# which cases to do. no names given = every case folder in data/raw
if len(sys.argv) > 1:
    cases = sys.argv[1:]
else:
    cases = []
    for c in sorted(os.listdir(RAW)):
        if os.path.isdir(os.path.join(RAW, c)):
            cases.append(c)

# start a new frames.csv when doing all cases, otherwise add to the one thats there
frames_path = os.path.join(OUT, "frames.csv")
if len(sys.argv) == 1 or not os.path.exists(frames_path):
    f = open(frames_path, "w")
    f.write("case,frame_new,frame_mask,n_frames\n")
    f.close()

for c in cases:
    recon_case(c)
