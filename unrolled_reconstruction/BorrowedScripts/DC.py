"""From Saberi, et al. https://github.com/MahdiSaberii/C_Plus_Mag.git"""

import torch
import torch.nn as nn

from flow_utils import InverseSoftplus

class DC_CG(nn.Module):
    """Conjugate-gradient data consistency, per frame: solves (E^H E + mu I) x = zf + mu (v - u)."""

    def __init__(self, mu, DF_Steps, num_of_unrolls, Share_params, SoftPlus=True, beta_softplus=20):
        super().__init__()
        self.SoftPlus_func = nn.Softplus(beta=beta_softplus)

        mu_raw = torch.tensor(mu, dtype=torch.float32)
        if SoftPlus:
            mu_raw = InverseSoftplus(beta=beta_softplus)(mu_raw)
        self.mu = nn.Parameter(mu_raw.clone() if Share_params else mu_raw.repeat(num_of_unrolls))

        self.SoftPlus     = SoftPlus
        self.iterations   = DF_Steps
        self.Share_params = Share_params