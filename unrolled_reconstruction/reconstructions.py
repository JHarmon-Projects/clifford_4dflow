import os
import numpy as np
import torch
import tkinter as tk
from tkinter import filedialog

from flow_utils import load_mat
from flow_unrolled import convert_to_2D_plus_time, build_flow_model, reconstruct_volume
from BorrowedScripts.ktgaussian import fun_mask_gen_2d

############################################################
# Settings
############################################################
model_name  = 'best_model.pt'           # Model from train.py
output      = 'reconstructions'         # Name of folder for reconstructions to be stored in
NT = 14                                 # Manual input about minimum number of time frames that all patients share
usrate = 10                             # Undersampling factor
gaussian_weight = 5                     # Divisor for sigma_x, sigma_y used in mask generation
patients = ['P001','P002','P003',
            'P004','P005','P006',
            'P007','P008','P009',
            'P010']                     # Patients

# Ask user to point to folder containing patient(s) k-space, segmentation mask, parameter csv, and coil sensitivity maps
root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)
folder_path = filedialog.askdirectory(title="Select Data Folder")
if folder_path == "":
    raise SystemExit("No folder selected.")

# Create folder for reconstructions to be stored in
os.makedirs(output, exist_ok=True)

# Initialize device/optimizer and load model
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
print(f"Device Used for Reconstructions: {device}")
model = build_flow_model(NT).to(device)
model.load_state_dict(torch.load(model_name, map_location = device))
model.eval()

############################################################
# Reconstruct each patient
############################################################
# Loop through patients
for name in patients:
    # Find patient and their k-space (crop if necessary) and coil sensitivity map
    patient_folder = os.path.join(folder_path, name)

    kdata_full = load_mat(os.path.join(patient_folder, 'kdata_full.mat'), key='kdata_full')
    coilmap    = load_mat(os.path.join(patient_folder, 'coilmap.mat'), key='coilmap')

    if kdata_full.shape[1] > NT:
        print(f'{name}: cropping number of time frames to {NT}')
        kdata_full = kdata_full[:, :NT]

    # Identify sizes for undersampling masks
    Nv, Nt, Nc, SPE, PE, FE = kdata_full.shape
    
    print(f"Reconstructing {name}...")

    # Convert to correct sizing
    ksp, coil = convert_to_2D_plus_time(kdata_full, coilmap)

    # Create undersampling mask  
    np.random.seed(2) # Use the same seed from train.py so that masks are the same as before
    mask_size = (PE, SPE)
    total_points = PE * SPE // usrate
    sigma_x      = PE / gaussian_weight
    sigma_y      = SPE / gaussian_weight
    mask = fun_mask_gen_2d(mask_size, total_points, NT, sigma_x, sigma_y)
    mask = np.transpose(mask, (2, 0, 1))

    # Reconstruct image
    recon = reconstruct_volume(model, ksp, coil, mask, device)

    # Store the reconstruction and the undersampling mask in our output folder
    np.save(os.path.join(output, f'{name}_recon.npy'), recon.astype(np.complex64))
    np.save(os.path.join(output, f'{name}_mask.npy'), mask.astype(np.float32))

    del ksp, coil, recon, kdata_full, coilmap # Clear everything so the next patient can be loaded in
    if device == 'cuda:0':
        torch.cuda.empty_cache() # Clear GPU memory if using one

print("Reconstructions complete.")