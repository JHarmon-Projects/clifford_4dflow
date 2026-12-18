import os
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
from tqdm import tqdm
from wakepy import keep
from skimage.metrics import structural_similarity
from matplotlib.animation import FuncAnimation, PillowWriter

from flow_utils import complex2magflow, load_mat, k2i_numpy, read_params_csv, IFFT
from flow_unrolled import convert_to_2D_plus_time, build_flow_model, train_step, reconstruct_volume
from BorrowedScripts.ktgaussian import fun_mask_gen_2d

############################################################
# Parameters, Other Initialization, and Important Functions
############################################################
# Distribute each patient into training, validation, and test groups
train_patients = ['P001', 'P002', 'P003', 'P004', 'P005', 'P006', 'P007', 'P008']
val_patients   = ['P009']
test_patients  = ['P010']

# Parameters
NT = 14                             # Manual input about maximum number of time frames that all patients share
usrate = 20                         # Undersampling factor (can be anything in train.py but to match the existing models, use 5, 10, or 20)
learning_rate = 1e-3                # Learning Rate of model
n_epochs = 5                        # Number of Training Epochs (Set to 0 if you just want to use the saved best_model_{usrate}x.pt model and not train the model)
split_size = 4                      # Number of slices to train on at once...range that my GPU could handle (GeForce RTX 5060) was 1-4. The higher the number, the faster the training is but more GPU memory intensive and less weight updates so compensate by increasing learning rate
default_VENC = [150, 150, 150]      # Default VENC values to use in case parameters cannot be loaded in
default_VOrder = [1, 2, 3]          # Default VOrder to use in case parameters cannot be loaded in
gaussian_weight = 5                 # Divisor for sigma_x, sigma_y used in mask generation
zoom = 5                            # Scaling factor for difference maps between magnitude of ground truth and reconstructed image 

# Manually found indices to best capture aorta for this dataset
showz = 13
showt = 13
showv = 0

# Ask user to point to folder containing patient(s) k-space, segmentation mask, parameter csv, and coil sensitivity maps
root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)
folder_path = filedialog.askdirectory(title="Select Data Folder")

# Check that correct folder was chosen and all patient data is in that folder
if folder_path == "":
    raise SystemExit("No folder selected.")

required_files = ["kdata_full.mat", "coilmap.mat"]
optional_files = ["segmask.mat", "params.csv"] # Can run script without these, but reconstruction will be less accurate 

missing = []
for name in train_patients + val_patients + test_patients:
    patient_folder = os.path.join(folder_path, name)
    if not os.path.exists(patient_folder):
        missing.append(f"{name}/ (folder not found)")
        continue
    for file in required_files:
        if not os.path.exists(os.path.join(patient_folder, file)):
            missing.append(f"{name}/{file}")
    for file in optional_files:
        if not os.path.exists(os.path.join(patient_folder, file)):
            print(f"Warning: {name}/{file} not found (velocity error or VENC will be affected)")

if missing:
    raise SystemExit("The selected folder is missing required data:\n  " + "\n  ".join(missing))
else:
    print('Folder found and all files detected.')

# Function for loading in patient data, but only called once it is needed to save on memory
def load_patient(name, folder_path, NT):
    # Basically CMRx4DFlow Demo for handling data
    # Load in k-space, segmentation mask, coil sensitivity maps, and parameters.
    folder_path = os.path.join(folder_path, name)
    kdata_full = load_mat(folder_path + '/kdata_full.mat', key='kdata_full') # [Nv, Nt, Nc, SPE, PE, FE]
    if kdata_full.shape[1] > NT:
        print(f'{name}: cropping number of time frames to {NT}')
        kdata_full = kdata_full[:, :NT]

    coilmap = load_mat(folder_path + '/coilmap.mat', key='coilmap')

    segmask = load_mat(folder_path + '/segmask.mat', key='segmask')

    params = read_params_csv(folder_path + '/params.csv')
    # Velocity encoding and order are required for accurate flow assessment so need values for them if parameters are having issues with importing (like I had)
    if params:
        VENC = params['VENC']
        VOrder = params['venc_order']
        print(f"{name} parameters imported.")
    else:
        VENC = default_VENC
        VOrder = default_VOrder
        print(f"{name}: parameters not found. Using default values (will add to inaccuracy).")

    # "Ground truth" image
    img = np.sum(k2i_numpy(kdata_full, ax=[-1, -2, -3]) * np.conj(coilmap), axis=-4)

    # Learned from an AI overview of the C+Mag paper and the following discussions that even though data is given in 3D+time format, we actually need to use 2D+time so have to convert data to account for this by initially taking the IFFT of FE
    ksp, coil = convert_to_2D_plus_time(kdata_full, coilmap)

    # Data formatting based on the CMRx4DFlow Demo
    Nv, Nt, Nc, SPE, PE, FE = kdata_full.shape
    print(f"Loaded {name}: Nv={Nv}, Nt={Nt}, Nc={Nc}, SPE={SPE}, PE={PE}, FE={FE}")

    # Again a trick from AI to allow for easier access to each patient's data
    return dict(name=name, ksp=ksp, coil=coil, img=img, segmask=segmask,
                VENC=VENC, VOrder=VOrder, Nv=Nv, Nt=Nt, SPE=SPE, PE=PE)

# Function to evaluate the accuracy of the model on one patient
def evaluate(model, patient, seed):
    # Fixed seed so that the undersampling mask is the same for every epoch
    np.random.seed(seed)

    # Initialize undersampling mask parameters
    PE = patient['PE']
    SPE = patient['SPE']
    total_points = PE * SPE // usrate
    pattern_num = NT
    sigma_x = PE / gaussian_weight
    sigma_y = SPE / gaussian_weight

    # Create mask
    mask = fun_mask_gen_2d((PE, SPE), total_points, pattern_num, sigma_x, sigma_y) # SPE, PE, NT
    mask = np.transpose(mask, (2, 0, 1))

    # Reconstruct image (reconstruct_volume switches the model to eval mode itself so need to switch back to training mode)
    with torch.no_grad():
        reconstructed_image = reconstruct_volume(model, patient['ksp'], patient['coil'], mask, device)
    model.train()

    # Magnitude and velocity of the ground truth and the reconstruction
    mag_gt,  flow_gt  = complex2magflow(patient['img'], venc=np.array(patient['VENC']))
    mag_recon, flow_recon = complex2magflow(reconstructed_image, venc=np.array(patient['VENC']))

    # Find NRMSE
    nrmse = np.linalg.norm(np.abs(mag_recon) - np.abs(mag_gt)) / np.linalg.norm(np.abs(mag_gt))

    # Velocity error inside segmentation mask
    vel_err = np.mean(np.abs(flow_recon - flow_gt)[:, :, patient['segmask'] > 0])

    return nrmse, vel_err, reconstructed_image

########################################################
# Example Undersampling Mask
########################################################
# Read the first training patient's SPE, PE sizes without loading its data
print('Loading in an example patient to create example undersampling mask...')
temp = load_patient(train_patients[0], folder_path, NT)
SPE, PE = temp['SPE'], temp['PE']
del temp

# Rest is almost entirely taken from the CMRx4DFlow Demo
# Initialize parameters for mask generating function
total_points = PE * SPE // usrate
mask_size    = (PE, SPE)
sigma_x      = PE / gaussian_weight
sigma_y      = SPE / gaussian_weight

# Create random undersampling mask and make sure dimensions are correct
np.random.seed(0)
mask = fun_mask_gen_2d(mask_size, total_points, NT, sigma_x, sigma_y)
mask = np.transpose(mask, (2, 0, 1))
actual_usrate = 1.0 / mask.mean()
print(f"Mask shape: {mask.shape} | target R = {usrate}x | actual R = {actual_usrate:.2f}x")

# Plot the undersampling mask(s) across PE/SPE dimension and across time
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle(f"Undersampling Mask (Target: {usrate}x, Actual: {actual_usrate:.2f}x)",
             fontsize=14, fontweight="bold")

# Panel 1: a single time-frame mask, displayed as (PE, SPE) for readability
axes[0].imshow(mask[0].T, cmap="gray", aspect="auto", interpolation="nearest", origin="lower")
axes[0].set_ylabel("PE", fontsize=12)
axes[0].set_xlabel("SPE", fontsize=12)
axes[0].set_title("Single-Frame Mask", fontsize=12)

# Panel 2: temporal evolution for a fixed SPE line (middle SPE index)
axes[1].imshow(mask[:, SPE // 2, :].T, cmap="gray", aspect="auto", interpolation="nearest", origin="lower")
axes[1].set_ylabel("PE", fontsize=12)
axes[1].set_xlabel("Time frame (Nt)", fontsize=12)
axes[1].set_title(f"Temporal Variation (fixed SPE={SPE // 2})", fontsize=12)

plt.tight_layout()
plt.show()

#############################################################
# Training Loop
#############################################################
# Initialize device/optimizer and create model
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
print(f"Device Used for Training: {device}")
model = build_flow_model(NT).to(device)
optimizer   = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Initialize model metrics
best_validation_error = np.inf
overall_training_loss = []
overall_validation_loss = []
overall_validation_velocity_error = []

# Check if are actually training and need validation patients or are just using the model
if n_epochs > 0:
    print('Loading in validation patient...')
    val_patient = load_patient(val_patients[0], folder_path, NT)
model.train()

# Training Block
with keep.running():
    training_start = time.time()
    for epoch in range(n_epochs):
        print('Beginning Training...')
        print('--------------------')
        print(f'Epoch {epoch + 1}:')
        print('--------------------')
        t0 = time.time()
        epoch_losses = []

        # Randomize training patients for each epoch
        for name in np.random.permutation(train_patients):
            # Load in one patient and can delete later to save memory
            patient = load_patient(name, folder_path, NT)

            # Since we do FFTs across FE dimension, we can use it to assess progress 
            FE = patient['ksp'].shape[1]
            bar = tqdm(total=patient['Nv'] * int(np.ceil(FE / split_size)),
                    desc=f"Epoch {epoch + 1}/{n_epochs} | {name}", unit="step")

            # Find undersampling mask parameters
            PE = patient['PE']
            SPE = patient['SPE']
            mask_size = (PE, SPE)
            total_points = PE * SPE // usrate
            sigma_x      = PE / gaussian_weight
            sigma_y      = SPE / gaussian_weight

            # Main Loop
            # Iterate through magnitude and velocity encodings to train model using L1/L2 Loss
            for v in range(patient['Nv']):
                # Iterate through FE dimension randomly and train model...here is where we decide how many slices we are going to train on at a time with .split(split_size)
                for f in torch.randperm(FE).split(split_size):
                    # Create training undersampling mask, allowed to be different between FE groups 
                    train_mask = fun_mask_gen_2d(mask_size, total_points, NT, sigma_x, sigma_y)
                    train_mask = np.transpose(train_mask, (2, 0, 1))

                    # Identify/track loss, update progress
                    loss = train_step(model, optimizer, patient['ksp'], patient['coil'], train_mask, v, f.tolist(), device)
                    epoch_losses.append(float(loss))
                    bar.update(1)
                    bar.set_postfix(loss=f"{np.mean(epoch_losses[-20:]):.3e}")

            bar.close()
            del patient

        # Evaluate model on validation patient
        print(f"Training for Epoch {epoch+1} is complete and beginning validation...")
        # Initialize and evaluate validation losses
        validation_nrmse = []
        validation_velocity = []
        nrmse, velocity_error, _ = evaluate(model, val_patient, seed = 1)

        # Add to existing validation losses for this epoch
        validation_nrmse.append(nrmse)
        validation_velocity.append(velocity_error)

        # Average losses for the epoch
        validation_error = np.mean(validation_nrmse)
        validation_velocity = np.mean(validation_velocity)

        # Track losses and report values
        training_loss = np.mean(epoch_losses)
        overall_training_loss.append(np.mean(epoch_losses))
        overall_validation_loss.append(validation_error)
        overall_validation_velocity_error.append(validation_velocity)
        print(f"Epoch completed in {(time.time() - t0) / 60:.1f} minutes.")
        print(f"Training Loss: {overall_training_loss[-1]:.4e}")
        print(f"Validation Loss: {overall_validation_loss[-1]:.4e}")
        print(f"Velocity Error: {overall_validation_velocity_error[-1]:.4e}")

        # Helpful idea from AI to save the best model from each epoch in case we want to just use the model rather than being forced to retrain the model
        if validation_error < best_validation_error:
            best_validation_error = validation_error
            torch.save(model.state_dict(), f'best_model_{usrate}x.pt')
            print("Best model saved...")

# Plot training and validation loss data 
if n_epochs > 0:
    total_seconds = time.time() - training_start
    hours, rest = divmod(total_seconds, 3600)
    minutes = rest / 60
    print(f"Total training time: {int(hours)} h {minutes:.1f} min "
          f"({total_seconds / n_epochs / 60:.1f} min per epoch on average)")
    del val_patient

    print('Training for all epochs complete!')
    epochs = np.arange(1, len(overall_training_loss) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, overall_training_loss, 'o-')
    axes[0].set_title('Training Loss'); axes[0].set_yscale('log')
    axes[1].plot(epochs, overall_validation_loss, 'o-', color='tab:orange')
    axes[1].set_title('Validation Loss')
    axes[2].plot(epochs, overall_validation_velocity_error, 'o-', color='tab:green')
    axes[2].set_title('Validation Velocity Error')
    for ax in axes:
        ax.set_xlabel('Epoch'); ax.grid(True)
    plt.tight_layout()
    plt.savefig(f'training_curves(R={usrate}x).png', dpi=150)
    plt.show()

############################################################
# Test Model on Test Patient
############################################################
# Load best model
model.load_state_dict(torch.load(f'best_model_{usrate}x.pt', map_location = device))

# Load test patient and evaluate
print('Beginning testing...')
test_patient = load_patient(test_patients[0], folder_path, NT)
nrmse, vel_err, img_recon = evaluate(model, test_patient, seed = 2)
print(f"Patient {test_patient['name']}: NRMSE = {nrmse:.4f}, Velocity Error = {vel_err:.4f}")

######################################################################
# Figures (one of my own and the ones used in CMRx4DFlow Demo)
######################################################################
img, segmask, VENC, VOrder = test_patient['img'], test_patient['segmask'], test_patient['VENC'], test_patient['VOrder']
mag_gt, flow_gt = complex2magflow(img, venc=np.array(VENC))
mag_recon, flow_recon = complex2magflow(img_recon, venc=np.array(VENC))

row, col = 3, 4
fig, axes = plt.subplots(row, col, figsize=(20, 15), constrained_layout=False)
fig.suptitle(f"Reconstruction Results {test_patients[0]} (US Rate: {usrate}x)", fontsize=14, fontweight="bold")

# ---------------- Row 1: Ground Truth ----------------
ax = axes[0, 0]
im = ax.imshow(np.abs(mag_gt[showv, showt, showz]).T, cmap="gray", origin="lower", aspect="auto")
ax.set_title("Magnitude GT", fontsize=11, fontweight="bold")
ax.set_xlabel("PE")
ax.set_ylabel("FE")
fig.colorbar(im, ax=ax, fraction=0.046)

for i in range(3):
    ax = axes[0, i + 1]
    img2d = flow_gt[i, showt, showz].T.astype(np.float32)  # no segmask for velocity
    im = ax.imshow(img2d, cmap="gray", origin="lower", aspect="auto", vmin=-VENC[i], vmax=VENC[i])
    ax.set_title(f"Velocity GT ({VOrder[i]})", fontsize=11, fontweight="bold")
    ax.set_xlabel("PE")
    ax.set_ylabel("FE")
    fig.colorbar(im, ax=ax, fraction=0.046)

# ---------------- Row 2: Unrolled Reconstruction ----------------
ax = axes[1, 0]
im = ax.imshow(np.abs(mag_recon[showv, showt, showz]).T, cmap="gray", origin="lower", aspect="auto")
ax.set_title("Magnitude Unrolled", fontsize=11, fontweight="bold")
ax.set_xlabel("PE")
ax.set_ylabel("FE")
fig.colorbar(im, ax=ax, fraction=0.046)

for i in range(3):
    ax = axes[1, i + 1]
    img2d = flow_recon[i, showt, showz].T.astype(np.float32)  # no segmask for velocity
    im = ax.imshow(img2d, cmap="gray", origin="lower", aspect="auto", vmin=-VENC[i], vmax=VENC[i])
    ax.set_title(f"Velocity Unrolled ({VOrder[i]})", fontsize=11, fontweight="bold")
    ax.set_xlabel("PE")
    ax.set_ylabel("FE")
    fig.colorbar(im, ax=ax, fraction=0.046)

# ---------------- Row 3: Difference Masked ----------------
seg2d = segmask[showz]

mag_diff = np.abs(np.abs(mag_recon) - np.abs(mag_gt))[showv, showt, showz]
ax = axes[2, 0]
im = ax.imshow((mag_diff * seg2d).T, cmap="gray", origin="lower", aspect="auto", vmin = 0, vmax = mag_gt.max()/zoom)
ax.set_title(f"Magnitude Difference (x{zoom})", fontsize=11, fontweight="bold")
ax.set_xlabel("PE")
ax.set_ylabel("FE")
fig.colorbar(im, ax=ax, fraction=0.046)

for i in range(3):
    ax = axes[2, i + 1]
    flow_diff = np.abs(flow_recon - flow_gt)[i, showt, showz] * seg2d
    im = ax.imshow(flow_diff.T.astype(np.float32), cmap="gray", origin="lower", aspect="auto",
                   vmin=0, vmax=VENC[i]/zoom)
    ax.set_title(f"Velocity Difference ({VOrder[i]})", fontsize=11, fontweight="bold")
    ax.set_xlabel("PE")
    ax.set_ylabel("FE")
    fig.colorbar(im, ax=ax, fraction=0.046)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f'reconstruction_results(R={usrate}x).png', dpi=150, bbox_inches='tight')
plt.show()

# Ground truth vs reconstruction with the segmentation mask outlined
seg = segmask > 0

gt_velocity    = np.sqrt(np.sum(flow_gt ** 2, axis=0)) 
recon_velocity = np.sqrt(np.sum(flow_recon ** 2, axis=0))

max_velocity   = np.percentile(gt_velocity[showt][seg], 99)
max_magnitude  = np.abs(mag_gt[0, showt, showz]).max()

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle(f"{test_patients[0]}: Ground Truth vs Reconstruction for R = {usrate}x", fontsize=14, fontweight="bold")

im = axes[0, 0].imshow(np.abs(mag_gt[0, showt, showz]).T, cmap='gray', origin='lower', aspect='auto', vmin=0, vmax=max_magnitude)
axes[0, 0].contour(seg[showz].T, levels=[0.5], colors="red", linewidths=1.2)
axes[0, 0].set_title('Ground Truth Magnitude', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel("PE")
axes[0, 0].set_ylabel("FE")
fig.colorbar(im, ax=axes[0, 0], fraction=0.046)

im = axes[0, 1].imshow(np.abs(mag_recon[0, showt, showz]).T, cmap='gray', origin='lower', aspect='auto', vmin=0, vmax=max_magnitude)
axes[0, 1].contour(seg[showz].T, levels=[0.5], colors="red", linewidths=1.2)
axes[0, 1].set_title('Reconstruction Magnitude', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel("PE")
axes[0, 1].set_ylabel("FE")
fig.colorbar(im, ax=axes[0, 1], fraction=0.046)

im = axes[1, 0].imshow(gt_velocity[showt, showz].T, cmap='jet', origin='lower', aspect='auto', vmin=0, vmax=max_velocity)
axes[1, 0].contour(seg[showz].T, levels=[0.5], colors="red", linewidths=1.2)
axes[1, 0].set_title('Ground Truth velocity', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel("PE")
axes[1, 0].set_ylabel("FE")
fig.colorbar(im, ax=axes[1, 0], fraction=0.046)

im = axes[1, 1].imshow(recon_velocity[showt, showz].T, cmap='jet', origin='lower', aspect='auto', vmin=0, vmax=max_velocity)
axes[1, 1].contour(seg[showz].T, levels=[0.5], colors="red", linewidths=1.2)
axes[1, 1].set_title('Reconstruction velocity', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel("PE")
axes[1, 1].set_ylabel("FE")
fig.colorbar(im, ax=axes[1, 1], fraction=0.046)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f'ground_truth_vs_recon_segmented(R={usrate}x).png', dpi=150, bbox_inches='tight')
plt.show()

# Create GIF to show magnitude images throughout cardiac cycle (probably more accurate to say systole, since that is when the aorta expels blood but)
# Collect magnitude images across all time frames at the slice of interest for both the ground truth and reconstructed image
gt_frames    = np.abs(mag_gt[0, :, showz])
recon_frames = np.abs(mag_recon[0, :, showz])
mag_max = gt_frames.max() # Use this to keep scale the same across all time frames

# Plot first time frame 
fig, axes = plt.subplots(1, 2, figsize=(13, 7))
img_gt    = axes[0].imshow(gt_frames[0].T,    cmap="gray", origin="lower", aspect="auto", vmin=0, vmax=mag_max)
axes[0].contour(seg[showz].T, levels=[0.5], colors="red", linewidths=1.2)
img_recon = axes[1].imshow(recon_frames[0].T, cmap="gray", origin="lower", aspect="auto", vmin=0, vmax=mag_max)
axes[1].contour(seg[showz].T, levels=[0.5], colors="red", linewidths=1.2)
axes[0].set_title("Ground Truth", fontsize=12, fontweight="bold")
axes[0].set_xlabel("PE")
axes[0].set_ylabel("FE")
axes[1].set_title("Reconstruction", fontsize=12, fontweight="bold")
axes[0].set_xlabel("PE")
axes[0].set_ylabel("FE")

# Use the FuncAnimation function to organize and animate the cardiac cycle into a .gif
title = fig.suptitle(f"GIF of Cardiac Cycle for {test_patient['name']}, Slice {showz}", fontsize=14, fontweight="bold")
def update(t):
    # Swap in frame t for both images
    img_gt.set_data(gt_frames[t].T)
    img_recon.set_data(recon_frames[t].T)
    return img_gt, img_recon

anim = FuncAnimation(fig, update, frames=NT, interval=25) # Average heart beat about 1 s, systole (portion that blood is ejected through aorta) is about a 1/3 of that, so with 14 frames, timing between frames is ~25 ms
anim.save(f'cardiac_cycle(R={usrate}x).gif', writer=PillowWriter(fps=5))
plt.close()
print("Saved cardiac_cycle.gif")

######################################################
# Other Performance Metrics
######################################################
# PSNR/SSIM for Reconstruction compared to Zero-Filled
# Need to create undersampling mask again
PE = test_patient['PE']
SPE = test_patient['SPE']
mask_size = (PE, SPE)
total_points = PE * SPE // usrate
sigma_x      = PE / gaussian_weight
sigma_y      = SPE / gaussian_weight

np.random.seed(2) # Seed 2 because that was the test seed
zf_mask = fun_mask_gen_2d(mask_size, total_points, NT, sigma_x, sigma_y)
zf_mask = torch.as_tensor(np.transpose(zf_mask, (2, 0, 1)))

# Manually reconstruct image without applying the model
zf_mask = zf_mask[None, None]
zf_ksp = test_patient['ksp']
zf_coilmap = torch.conj(test_patient['coil'])[:, :, None]
# Normally would insert model here but now we just do it by hand
zf_img = torch.sum((IFFT(zf_ksp * zf_mask) * zf_coilmap), dim=2)
zf_img = zf_img.permute(0, 2, 3, 4, 1).numpy()

# Now find magnitude and flow information for this zero filled and the reconstructed images
VENC = test_patient['VENC']
mag_zf, flow_zf = complex2magflow(zf_img, venc = np.array(VENC))
# Already have ground truth and reconstructed flow data from above
# Calculate different metrics
# RMSE
recon_rmse = np.sqrt(np.mean((mag_recon - mag_gt) ** 2))
zf_rmse = np.sqrt(np.mean((mag_zf - mag_gt) ** 2))

# PSNR
recon_psnr = 20 * np.log10(mag_gt.max() / recon_rmse)
zf_psnr = 20 * np.log10(mag_gt.max() / zf_rmse)

# SSIM (averaged across all time framces)
recon_ssim = np.mean([structural_similarity(mag_gt[0,t], mag_recon[0,t], data_range=mag_gt[0,t].max() - mag_gt[0,t].min()) for t in range(mag_gt.shape[1])])
zf_ssim = np.mean([structural_similarity(mag_gt[0,t], mag_zf[0,t], data_range=mag_gt[0,t].max() - mag_gt[0,t].min()) for t in range(mag_gt.shape[1])])

# Report values
print(f"Zero-filled:    PSNR = {zf_psnr:.2f} dB, SSIM = {zf_ssim:.3f}")
print(f"Unrolled Recon: PSNR = {recon_psnr:.2f} dB, SSIM = {recon_ssim:.3f}")

unet_params  = sum(p.numel() for p in model.Network.parameters())          # U-Net only
total_params = sum(p.numel() for p in model.parameters())                  # whole unrolled network
trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"U-Net parameters:       {unet_params:,}")
print(f"Total parameters:       {total_params:,}")
print(f"Trainable parameters:   {trainable:,}")
