""" Combined utility functions from Saberi, et al. and CMRx4DFlow Demo"""
import numpy as np
import pandas as pd
import torch
import h5py
import scipy

##############################################################################
# Saberi, et al. utils
##############################################################################
class InverseSoftplus(torch.nn.Module):
    def __init__(self, beta=1.0):
        super().__init__()
        self.beta = beta

    def forward(self, y):
        return (1.0 / self.beta) * torch.log(torch.expm1(self.beta * y))


def FFT(image, axis=(-2, -1)):
    return torch.fft.ifftshift(torch.fft.fftn(torch.fft.ifftshift(image, dim=axis), dim=axis, norm='ortho'), dim=axis)


def IFFT(kspace, axis=(-2, -1)):
    return torch.fft.fftshift(torch.fft.ifftn(torch.fft.fftshift(kspace, dim=axis), dim=axis, norm='ortho'), dim=axis)


def MsEHEx(x, Coil, Mask):
    """Normal operator E^H E x."""
    return torch.sum(IFFT(Mask * FFT(x * Coil)) * torch.conj(Coil), axis=1, keepdim=True)

def L1_L2_Loss(recon, label):
    return (torch.norm(recon - label, p=2) / torch.norm(label, p=2)
            + torch.norm(recon - label, p=1) / torch.norm(label, p=1))

##############################################################################
# CMRx4DFlow Utils
##############################################################################
def k2i_numpy(x, ax=None):
    """
    Convert k-space into image with ifft.

    Args:
        x (np.ndarray):
            K-space array (typically complex-valued).
        ax (list[int] | tuple[int] | None):
            Axes along which to apply the inverse FFT. If None, defaults to [-2, -1].

    Returns:
        np.ndarray:
            Image-domain array with the same shape as x.

    """
    if ax is None:
        ax = [-2, -1]
    return scipy.fft.fftshift(
        scipy.fft.ifftn(
            scipy.fft.ifftshift(x, axes=ax),
            axes=ax,
            norm="ortho",
            workers=-1,
        ),
        axes=ax,
    )

def complex2magflow(x, venc=None):
    """
    Convert complex 4D Flow images into magnitude and velocity.

    Args:
        x (np.ndarray):
            Complex image array with velocity-encoding dimension first: x[v, ...].
              - v=0: reference / flow-compensated encoding
              - v=1..Nv-1: flow-encoded directions (typically 3 directions)
        venc (np.ndarray | None):
            Per-direction VENC values corresponding to x[1:] (typically shape (3,)).
            If provided, phase (radians) is converted t o velocity units via:
                vel = phase / pi * VENC

    Returns:
        mag (np.ndarray):
            Image Magnitude.
        flow (np.ndarray):
            If venc is None:
                Wrapped phase difference in radians:
                    angle(x[1:] * conj(x[0:1]))
            If venc is provided:
                Velocity (same physical units as venc) computed as:
                    angle(x[1:] * conj(x[0:1])) / pi * VENC
    """
    mag = np.abs(x)
    flow = np.angle(x[1:] * np.conj(x[0:1]))
    if venc is not None:
        flow = flow / np.pi * venc[:, None, None, None, None]
    return mag, flow

def read_params_csv(filepath):
    """
    Read acquisition/reconstruction parameters from a CSV file.

    The CSV is expected to have at least one row; only the first row is used.
    Values are parsed into Python/numpy types according to field name:

    - Array-like fields are split by ';' and stripped:
        * resolution, FOV, VENC -> list[float]
        * matrix_size           -> np.ndarray[int]
        * spatial_order         -> list[str]
        * venc_order            -> list[str]
    - Scalar float fields:
        * RR, FA, TE, TR, field_strength -> float
    - Missing (NaN) values are converted to None.
    - All other fields are returned as-is.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    dict | None
        Parsed parameters dictionary, or None if the CSV is empty.

    Raises
    ------
    RuntimeError
        If the file cannot be read or parsing fails.
    """
    try:
        df = pd.read_csv(filepath, encoding="utf-8")
        if df.empty:
            return None

        row = df.iloc[0]

        array_fields = {"resolution", "FOV", "VENC", "matrix_size", "spatial_order", "venc_order"}
        float_list_fields = {"resolution", "FOV", "VENC"}
        int_array_fields = {"matrix_size"}
        float_scalar_fields = {"RR", "FA", "TE", "TR", "field_strength"}

        params = {}

        for key, value in row.items():
            if pd.isna(value):
                params[key] = None
                continue

            if key in array_fields:
                items = [s.strip() for s in str(value).split(";") if s.strip() != ""]
                if key in int_array_fields:
                    params[key] = np.array([int(float(v)) for v in items], dtype=int)
                elif key in float_list_fields:
                    params[key] = [float(v) for v in items]
                else:
                    params[key] = items
                continue

            if key in float_scalar_fields:
                params[key] = float(value)
                continue

            params[key] = value

        return params

    except Exception as exc:
        raise RuntimeError(f"Failed to read params CSV: {filepath}") from exc

# Changed function for importing .mat files as they were really giving me some trouble
def load_mat(path, key):
    with h5py.File(path, "r") as f:
        x = f[key][()]
    if x.dtype.names and "real" in x.dtype.names:
        x = x["real"] + 1j * x["imag"]
    return x