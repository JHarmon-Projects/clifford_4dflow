""" New functions that are required for use of the model with the dataset from CMRx4DFlow...
    Since this was a rather challenging project for me, the structure of these functions was 
    heavily influenced by AI, but I tried my hardest to rewrite them myself so I could 
    understand what each does and why it is required, as well as comment each function out 
    to explain my understanding of their innerworkings. """

import torch
import torch.nn.functional as F

from flow_utils import IFFT, L1_L2_Loss, k2i_numpy, IFFT, MsEHEx
from BorrowedScripts.Unrolled_Network import UnrolledNet_PDDL
from BorrowedScripts.DC import DC_CG

#############################################################################
# Data preparation
#############################################################################
def convert_to_2D_plus_time(kdata, coilmap):
    # Conversion from [NT, ..., SPE, PE, FE] which is 3D + time to [..., NT, SPE, PE] which is 2D + time and can be used in the U-Net.
    # k-space data is imported with shape -> [Nv, NT, Nc, SPE, PE, FE]
    # IFFT only on the FE dimension as it is fully sampled and can be iterated through with no loss of data
    fe_ifft = k2i_numpy(kdata, ax=[5]) # [Nv, NT, Nc, SPE, PE, FE]

    # Format k-space (now with FE dimension in "image domain") and coil sensitivity maps into shape that we will use for the rest of the pipeline
    ksp = torch.as_tensor(fe_ifft, dtype=torch.complex64).permute(0, 5, 2, 1, 3, 4) # [Nv, ifft(FE), Nc, NT, SPE, PE]
    coil = torch.as_tensor(coilmap, dtype=torch.complex64).permute(3, 0, 1, 2) # [FE, Nc, SPE, PE]
    return ksp, coil

##############################################################################
# Network
##############################################################################
class DC_CG_Batched(DC_CG):
    # AI suggested improvement to the data consistency step where since we are not doing the same steps through time that Saberi, et al. used, we can just do the data consistency step for all time frames at once
    def forward(self, zf, Coil, Mask, unroll_idx, v, u):
        # Structure is very similar to DC_CG from DC.py, but now we can remove the iteration through T
        mu_val = self.mu if self.Share_params else self.mu[unroll_idx]
        if self.SoftPlus:
            mu_val = self.SoftPlus_func(mu_val)

        # Convert all frames to complex at once, basically just manually doing the frame function for all time frames
        NT       = zf.shape[1] // 2
        zf_real = zf[:, :NT]
        zf_imag = zf[:, NT:]
        zf_complex = torch.complex(zf_real, zf_imag)

        v_real = v[:, :NT]
        v_imag = v[:, NT:]
        v_complex = torch.complex(v_real, v_imag)
        
        u_real = u[:, :NT]
        u_imag = u[:, NT:]
        u_complex = torch.complex(u_real, u_imag)

        # Initialize the terms needed for the cg_solve
        p_now    = zf_complex + mu_val * (v_complex - u_complex)
        r_now    = torch.clone(p_now)
        b_approx = torch.zeros_like(p_now)

        # CG Solve is same as before, but now we keep the inner products for each NT and Nv separate and need some sizing operations
        for _ in range(self.iterations):
            q = MsEHEx(p_now[:, None], Coil[:, :, None], Mask[:, None])[:, 0] + mu_val * p_now
            rr_now   = torch.sum(r_now * torch.conj(r_now), dim=(2, 3), keepdim=True)
            alpha    = rr_now / torch.sum(q * torch.conj(p_now), dim=(2, 3), keepdim=True)
            b_approx = b_approx + alpha * p_now
            r_next   = r_now - alpha * q
            p_now    = r_next + torch.sum(r_next * torch.conj(r_next), dim=(2, 3), keepdim=True) / rr_now * p_now
            r_now    = r_next

        return torch.cat([b_approx.real, b_approx.imag], dim=1) # Same as stack_frames output but don't need to "stack" frames since we process them all at the same time

class FlowNet(UnrolledNet_PDDL):

    def denoise(self, x, k):
        # Since U-Net is downsampling/upsampling multiple times, we want input data dimensions (SPE, PE) to be multiples of 4 so that the data can handle multiple halvings
        SPE = x.shape[2]
        PE = x.shape[3]

        # Check the remainder of SPE, PE with 4 to check for divisibility
        pad_SPE = (-SPE) % 4
        pad_PE = (-PE) % 4

        # If either have a remainder, pad that dimension...I'm not really sure how much this padding impacts the accuracy of the model, but I figured anything was better than not being able to use this architecture
        if pad_SPE > 0 or pad_PE > 0:
            x = F.pad(x, (0, pad_PE, 0, pad_SPE), mode="reflect")
        return super().denoise(x, k)[..., :SPE, :PE]

def build_flow_model(NT):
    # Settings from Saberi, et al. (I didn't change any of these, only kept what I use)
    init = {"mu": 0.2, "beta_ADMM": 0.2}
    model = FlowNet(init, Unrolls=10, DF_Steps=10, Share_params=False, SoftPlus=True, beta_softplus=20, n_frames=NT)

    # Using a modified data consistency step that can speed up training time so need to specify the DC model to use
    model.DataConsistency = DC_CG_Batched(0.2, 10, 10, False, True, 20)
    return model

##############################################################################
# Training / inference
##############################################################################
def train_step(model, opt, ksp, coil, mask, v, f, device):
    # Training step
    # Create slice using make_batch and reconstruct the image using the model-in-training
    batch = make_batch(ksp, coil, mask, v, f, device)
    recon = model(batch["scaled_zero_filled_image"], batch["coilmap"], batch["mask"])

    # L1/L2 Loss Function used...No real reason for this one over the others, but it gives decent results so I kept it
    loss = L1_L2_Loss(recon, batch["scaled_real_image"])

    # Training structure from Homework 6 codes
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()

@torch.no_grad()
def reconstruct_volume(model, ksp, coil, mask, device):
    # Full reconstruction of images to allow for validation/test accuracy and velocity assessments
    model.eval() # Switch to evaluation mode

    # Create empty tensor to hold reconstructed images
    Nv = ksp.shape[0]
    FE = ksp.shape[1]
    model_recon = torch.zeros(Nv, FE, *ksp.shape[3:], dtype=torch.complex64)  # [Nv, FE, NT, SPE, PE]

    # Iterate through the reference and flow encodings and all FE slices to get fully reconstructed images
    for v in range(Nv):
        for f in range(FE):
            batch = make_batch(ksp, coil, mask, v, [f], device)
            model_recon[v, f] = (model(batch["scaled_zero_filled_image"], batch["coilmap"], batch["mask"]) * batch["scale"])[0].cpu()
            
    # Reformat reconstructed image tensor to [Nv, NT, SPE, PE, FE], which is the same layout as the ground truth images.
    model_recon = model_recon.permute(0, 2, 3, 4, 1).numpy() 
    return model_recon


def make_batch(ksp, coil, mask, v, f, device):
    # Originally named for creating batches for training, but I simplified it down to just train on one slice at a time
    # Load in k-space, coil sensitivity maps, and mask for this slice, then add dimensions to allow for proper matrix multiplication later
    full_ksp = ksp[v, f].to(device)                   # [split_size (4 initially), Nc, NT, SPE, PE]
    coilmap = coil[f].to(device)                      # [split_size, Nc, SPE, PE]
    batch_mask = torch.as_tensor(mask).to(device)     # [NT, SPE, PE]
    batch_mask = batch_mask[None]                     # [1, NT, SPE, PE]
    batch_coilmap = coilmap.conj()[:,:,None]          # [split_size, Nc, 1, SPE, PE]

    # Create a zero filled image using the undersampling mask and "real" image using the full k-space so that we can compare the two with a loss function
    zero_filled_image = torch.sum((IFFT(full_ksp * batch_mask[:,None]) * batch_coilmap), dim=1)     # [split_size, NT, SPE, PE]  (batch_mask[:, None] is [split_size, 1, NT, SPE, PE] and is the same mask for every coil)
    real_image = torch.sum((IFFT(full_ksp) * batch_coilmap), dim=1)                                 # [split_size, NT, SPE, PE]

    # Need to scale the zero_filled and "real" images so that comparisons are accurate across training
    scale = zero_filled_image.abs().amax(dim=(1, 2, 3), keepdim=True)
    scaled_zero_filled_image = zero_filled_image / scale
    scaled_real_image = real_image / scale
    return dict(scaled_zero_filled_image=torch.cat([scaled_zero_filled_image.real, scaled_zero_filled_image.imag], dim=1),
                 scaled_real_image=scaled_real_image, coilmap=coilmap, mask=batch_mask, scale=scale)