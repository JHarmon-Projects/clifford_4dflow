# EE5561 Image Processing Final Project: Reconstruction Section

Written by Thomas Mercer (merce122@umn.edu)

## Credit

Most of this code was adapted from Saberi, et al. "MRI Reconstruction with Complex and Magnitude-Only Measurements (C+Mag)" (https://github.com/MahdiSaberii/C_Plus_Mag.git) and from the demos provided by the CMRx4DFlow2026 team (https://github.com/CmrxRecon/CMRx4DFlow2026.git). The files in `BorrowedScripts/` and `unet/` come from these sources.

The portion of the dataset that is used for testing and evaluating this code was downloaded from https://www.synapse.org/Synapse:syn64545434/wiki/630587. 

## AI Use Disclosure

As this was a rather ambitious idea for me (as a hardware-focused PhD student with limited significant programming experience (obviously have worked with python/matlab for a long time but nothing to this level)) to implement, I used AI tools to create the initial integration of the demos from CMRx4DFlow and Saberi, et al. to get the pipeline up and running. I then worked through every function/line throughout the pipeline and tried to rewrite nearly everything from my own understanding and adding as many comments as I could to try to illustrate my understanding, not only for grading purposes, but also for my own learning. As I came to learn, many of the steps in this pipeline (especially given that the unrolled network and U-Net were already built) were not as complicated as I thought they would be, but for steps/tricks that I could not have come up with myself, I try to give credit to the AI for the sake of transparency, as it served as an incredible tool throughout this project for helping me learn about network training and what is required for reconstruction pipelines. Note that absolutely no AI was used to write the final report.

## Requirements

- Python 3.12 or 3.13. The dataset provides `.mat` files that need `h5py`, and the newest Python versions (e.g. 3.15) did not yet have ready-made `h5py`/`scikit-image` packages, so `pip` tried to compile them and failed.
- Packages: `numpy pandas h5py scipy torch matplotlib tqdm scikit-image`
- An NVIDIA CUDA-capable GPU is very helpful (training on a CPU is extremely slow).

## Instructions

### 1. Download the dataset
**Note:** The size of the dataset is ~16 GB, so make sure you have storage space and download it to a place that can handle it. I had multiple errors with OneDrive deleting data while downloading, so make sure every patient's data was loaded properly. P011 seems to have issues, so it is not included in the training/validation/test data.

You will be able to choose the folder that holds the patient data, but the easiest way to go about this is to move the data into the same folder as `train.py` and all other provided scripts.

The dataset is formatted as:

```
P0__ (P001 to P011)
├── kdata_full.mat   (k-space)
├── segmask.mat      (segmentation masks)
├── coilmap.mat      (coil sensitivity maps)
└── params.csv       (encoding and scanning parameters)
```

### 2. Set up Python

In VS Code (if other text editor, I don't know how those work so these instructions may not work), open the folder that contains all scripts/data. In a new terminal, run:

```powershell
cd unrolled_reconstruction # just to make sure
py install 3.12
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install numpy pandas h5py scipy matplotlib tqdm scikit-image wakepy
```

- If PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and activate again.
- **GPU:** on Windows, `pip install torch` installs a CPU-only version. For an NVIDIA GPU, install `torch` with the command from https://pytorch.org/get-started/locally/ instead. For my NVIDIA GeForce RTX 5060, the terminal command is: `pip install torch --index-url https://download.pytorch.org/whl/cu128`

### 3. Run

Once libraries are installed, you can simply run

```powershell
python train.py
```

to train the network and see reconstruction comparisons to the ground truth images (i.e. full k-space), or

```powershell
python reconstructions.py
```

if you want to reconstruct all of the images (provided in the dataset) for segmentation purposes. `reconstructions.py` uses the saved `best_model.pt`, so its `NT`, `usrate` and `gaussian_weight` must match the settings the model was trained with. The `P0.._recon.npy` files that are output have shape [4, NT, SPE, PE, FE], where the first element is organized as 0 - magnitude, 1 - Flow, Direction RL(right-left), 2 - Flow, Direction AP (Anterior-Posterior), 3 - Flow, Direction HF (Head-Foot). NT, SPE determines the time frame, slice that is shown.

To then plot those reconstructions for individual patients, run

```powershell
python plot_recons.py
```

and if you'd instead like to see all the outputs of the training section for one patient, you can run the demo with 

```powershell
python recon_demo.py
```

Note that simply changing the `usrate` at the top of any of aforementioned scripts to [5, 10, 20] will load in the saved model for that acceleration rate (for `train.py` this requires requires `n_epochs = 0`) and outputs will be created for that acceleration rate. If values other than [5, 10, 20] are desired to be explored, run `train.py` with a new `usrate` and then run the other scripts with that `usrate` after `best_model_{usrate}x.pt` is saved, ensuring that the `usrate` is updated in the other scripts. 

Time Estimates
├── train.py -------------------> ~ 1h for 5 epochs
├── reconstructions.py ---------> ~ 10 min
├── plot_recons.py -------------> ~ 1 min
└── recon_demo.py --------------> ~ <5 min


When a folder picker opens, choose the folder that **contains the patient folders** (P001, P002, ...), not a single patient's folder.

### Parameters to be aware of (top of `train.py`)

| Parameter | Description |
|---|---|
| `train_patients`, `val_patients`, `test_patients` | dividing of patients into different categories |
| `NT` | number of time frames to use that all patients share |
| `usrate` | undersampling rate |
| `learning_rate` | model learning rate |
| `n_epochs` | number of epochs; set to 0 if you just want to run the saved model and not train (training overwrites `best_model.pt`) |
| `split_size` | number of slices to train on at once |
| `default_VENC` | default VENC values to use if parameters fail to load |
| `default_VOrder` | default VOrder to use if parameters fail to load |
| `gaussian_weight` | divisor for `sigma_x`, `sigma_y` used in mask generation |

## Outputs

**`train.py`**
- `best_model.pt`: trained network weights
- `training_curves.png`: training progress (only when training)
- `reconstruction_results.png`: ground truth vs reconstruction for one test patient
- `ground_truth_vs_recon_segmented.png`: ground truth vs reconstruction on the test patient, with the aorta segmented and velocity magnitude maps
- `cardiac_cycle.gif`: GIF of the magnitude images throughout all time frames

**`reconstructions.py`**
- `reconstructions/`: `.npy` files of the reconstruction and undersampling mask used for every patient, which can then be used for other data analysis

**Not outputs of either, but included because I thought they were cool** (in `fun figures/`)
- `streamlines_cycle.gif`: MATLAB-produced GIF of the streamlines based on the ground truth and reconstructed data, to further emphasize the accuracy of the reconstruction
- `P0__ground_truth.png`: early figures that an AI tool created that helped to illustrate the variation in aortic shapes between patients
