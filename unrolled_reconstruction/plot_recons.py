import numpy as np
import matplotlib.pyplot as plt

############################################################
# Settings
############################################################
file  = 'reconstructions/P008_recon.npy'
t     = 13          # Time frame
z     = 13          # SPE slice
VENC  = 150         # Velocity colour limit (cm/s)

############################################################
# Plot
############################################################
recon = np.load(file)
print(f'{file}: {recon.shape}')

labels = ['Magnitude', 'Velocity RL', 'Velocity AP', 'Velocity HF']
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for c, ax in enumerate(axes):
    if c == 0:
        im = ax.imshow(recon[c, t, z].T, cmap='gray', origin='lower', aspect='auto',
                       vmin=0, vmax=np.percentile(recon[0, t], 99))
    else:
        im = ax.imshow(recon[c, t, z].T, cmap='gray', origin='lower', aspect='auto',
                       vmin=-VENC, vmax=VENC)
    ax.set_title(labels[c], fontweight='bold')
    ax.set_xlabel('PE')
    ax.set_ylabel('FE')
    fig.colorbar(im, ax=ax, fraction=0.046)

fig.suptitle(f'Time frame {t}, SPE slice {z}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()