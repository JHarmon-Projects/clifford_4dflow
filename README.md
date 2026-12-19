EE 5561 Final Project, CNN Enjoyers and Enthusiasts
Clifford Steerable CNNs for Aortic Segmentation in 4D Flow MRI
Thomas Mercer (merce122@umn.edu), James Harmon (harmo330@umn.edu)


OVERVIEW
--------
The code has two parts.

1. Segmentation (project folder). Reconstructs the fully sampled k-space into magnitude and velocity
   volumes, then trains and tests the plain U-Nets, the plain Clifford U-Nets and the Clifford-steerable
   U-Nets with 4-fold cross validation, plus the rotation, data efficiency and reconstruction tests.
   The data (data folder) is not included in this zip, see DATA below.

2. Unrolled reconstruction (unrolled_reconstruction folder). Trains the unrolled ADMM network that
   reconstructs images from 5x, 10x and 20x undersampled k-space. It has its own README.md with its
   own setup.

All scripts use relative paths, so run every command from the project folder (or from
unrolled_reconstruction for part 2).


DATA
----
We use the CMRx4DFlow2026 training set (aorta cases), download part ChallengeData-R1R2-part-000 from
the challenge Synapse page. The data is not included here because of the challenge data use terms.
Put each case in its own folder like this

    data/raw/GE_P001/kdata_full.mat
    data/raw/GE_P001/coilmap.mat
    data/raw/GE_P001/segmask.mat
    data/raw/GE_P001/params.csv

We used 11 cases, GE_P001 to GE_P010 and Philips_P005.


ENVIRONMENT
-----------
Preprocessing (recon.py, convert_recon.py) was run on a laptop CPU with
    Python 3.9.12, h5py 3.6.0, numpy 1.22.4, scipy 1.7.3, matplotlib 3.5.1

Training and testing (train.py, summarize.py) was run on MSI (Agate, msigpu partition, one NVIDIA
V100 or A100 GPU per job) with
    Python 3.8.3, torch 2.4.1 (CUDA 12.1 build), numpy 1.24.4, scipy 1.10.1, matplotlib 3.7.5
The packages the code needs are in requirements.txt. Install with
    pip install -r requirements.txt
The full package list from the MSI environment (pip freeze) is in requirements_msi_full.txt, only as a
record. It has local build paths in it, so dont install from that one.
summarize.py only needs numpy, scipy and matplotlib, so it also runs on a laptop.

MSI note. With the cuda/12.0 module, PyTorch 2.4.1 sometimes woudl fail with a libnvJitLink import error. Run
this once in each new terminal before running anything
    export LD_LIBRARY_PATH=~/.local/lib/python3.8/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH
(our batch scripts did this automatically so you should be good to run without it, it was just a fix in case you encountered the same issues as we did)


STEP 1. RECONSTRUCT THE INPUTS  (a few minutes per case on a laptop)
--------------------------------------------------------------------
    python recon.py              (all cases)
    python recon.py GE_P001      (one case)

Makes data/processed/<case>.npz (magnitude, velocity, mask, peak systole frame, VENC) and
data/processed/frames.csv. Peak systole is picked without the reference mask, as the frame with the
highest 99th percentile speed among voxels with real signal. frames.csv also lists the frame the old
mask-based method picked, for comparison. Quick check figures go in figures/recon_<case>.png.


STEP 2. TRAIN AND TEST ONE GROUP ON ONE FOLD
--------------------------------------------
    python train.py --group F --fold 0

Groups
    A   magnitude only, plain U-Net (batch norm, ReLU, max pooling)
    B   magnitude + speed |v|, plain U-Net
    C   magnitude + vx, vy, vz, plain U-Net
    I   magnitude only, matched U-Net (no normalization, SiLU, average pooling, like the Clifford nets)
    H   magnitude + vx, vy, vz, matched U-Net
    D   plain Clifford U-Net, magnitude + velocity multivector
    E   plain Clifford U-Net, magnitude only
    F   Clifford-steerable U-Net, magnitude + velocity multivector
    G   Clifford-steerable U-Net, magnitude only
In the results, D_norm and F_norm are D and F with --norm, F_relax1 is F with --relax 1, and C_w28 and
H_w28 are C and H with --width 28 (about the same number of parameters as F_relax1).

Options
    --fold 0-3        which cross validation fold (each case is a test case in exactly one fold)
    --seed N          random seed (default 0)
    --noaug           no random flips or 90 degree turns during training
    --ntrain N        use only N of the training patients (same patients for every group)
    --norm            equivariant multivector normalization in the Clifford nets
    --lam X           symmetry penalty with weight X (90 degree turn consistency, for the U-Nets)
    --relax X         relaxed steerable layers (group F). adds a small learned non-symmetric part to each
                      kernel, pulled toward zero with weight X
    --width N         number of channels in the first layer (default 16 for the U-Nets and the
                      steerable nets, 6 for the plain Clifford nets)
    --eval_only       skip training and load the saved checkpoint
    --test_dir DIR    also test on the cases in DIR (same file format as data/processed)

Settings shared by every run. 32x32x32 patches (2/3 centered on the aorta), batch size 4,
100 epochs of 50 steps, Adam with learning rate 1e-3, Dice + cross entropy loss, best epoch picked
by validation Dice.

Outputs (named by group, options, fold and seed, so runs never overwrite each other)
    checkpoints/<run>.pt          best model weights
    results/<run>.csv             test Dice and HD95 for each test case
    results/rot_<run>.csv         test Dice after in-plane rotations of 0 to 90 degrees
    logs/<run>.csv                training loss and validation Dice for every epoch
    figures/pred_<run>.png        prediction vs reference mask for one test case

Approximate time per fold (we got either a V100 or an A100, so times vary). Plain and matched U-Nets
1 to 2 minutes, plain Clifford nets about 6 minutes, steerable Clifford nets 6 to 21 minutes,
relaxed steerable about 7 minutes on an A100.


STEP 3. RUN ALL THE EXPERIMENTS
-------------------------------
jobs.txt lists every run in our report (one line of train.py options per run, lines without --fold run
all 4 folds). The last section of it segments the unrolled reconstructions, so do Step 5 parts 1 and 2
first, or delete those lines. Run the whole list one line at a time with
    bash run_all.sh jobs.txt
or keep it running after closing the terminal with
    mkdir -p logs
    nohup bash run_all.sh jobs.txt > logs/run_all.txt 2>&1 &
Progress goes to logs/progress.txt, and it makes the summary (Step 4) at the end.

We ran these on MSI as separate Slurm batch jobs and Jupyter sessions, using these same lines. We left
out extra seeds and the 4 patient runs for group F because of compute limits. Total cost was roughly 13
to 15 GPU hours, most of it the steerable runs.


STEP 4. SUMMARIZE
-----------------
    python summarize.py

Prints the main table (Dice and HD95 for all cases and for the GE cases only, plus the Philips case),
paired Wilcoxon tests between groups, the rotation test, the data efficiency results, the
reconstruction test and the relaxed steerable symmetry breaking size, and saves
figures/rotation_test.png, figures/data_efficiency.png and figures/recon_dice.png.
Our own output is in results/summary.txt.


STEP 5. SEGMENT THE UNROLLED RECONSTRUCTIONS
--------------------------------------------
1. Run the reconstruction network for each acceleration rate (see unrolled_reconstruction/README.md).
   It writes P0xx_recon.npy files, float32 [4, 14 frames, SPE, PE, FE] with channel 0 the magnitude
   and channels 1 to 3 the velocity in cm/s. Its P001 to P010 are our GE_P001 to GE_P010.
2. Convert each rate to our format at the same peak systole frame
       python convert_recon.py path/to/reconstructions_5x recon_5x
       python convert_recon.py path/to/reconstructions_10x recon_10x
       python convert_recon.py path/to/reconstructions_20x recon_20x
   This writes data/recon_5x/<case>.npz and data/recon_5x/checks.csv (magnitude correlation, velocity
   error and velocity correlation inside the aorta, compared with the fully sampled data). Cases whose
   peak frame is past the 14 reconstructed frames are skipped, which leaves 6 GE cases.
3. Test the trained seed 0 models on them (the last section of jobs.txt). Each case is scored by the
   fold model that never trained on it, for example
       python train.py --group C --fold 0 --eval_only --test_dir data/recon_5x
   then   python summarize.py


TRAINED WEIGHTS AND QUICK DEMO
------------------------------
Trained weights for every run are here
    (I am going to add this after I go abck to the center
Download the checkpoints folder into the project folder. Then, after Step 1, this runs inference with a
saved model on its fold's test cases without retraining (writes results/processed_<run>.csv)
    python train.py --group F --fold 0 --eval_only --test_dir data/processed


FILES
-----
    recon.py            k-space to magnitude and velocity volumes at peak systole
    train.py            data loading, augmentation, all networks, training, testing, rotation test
    summarize.py        tables, statistics and figures from all finished runs
    convert_recon.py    converts the unrolled reconstructions into our input format
    jobs.txt            every run in our report, one per line
    run_all.sh          runs a jobs file one line at a time, then summarizes
    requirements.txt    packages the code needs
    requirements_msi_full.txt   full pip freeze of the MSI training environment (record only)
    results/            our per case results (csv), rotation results and results/summary.txt
    logs/               training loss and validation Dice for every epoch of every run
    figures/            our summary figures and one prediction figure per run
    unrolled_reconstruction/   the reconstruction network (see its README.md)
