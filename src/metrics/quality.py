# src/metrics/quality.py

"""
Image reconstruction quality metrics.
"""

import numpy as np


def compute_psnr(original, reconstructed, max_val=255.0):
    """
    Compute Peak Signal-to-Noise Ratio (PSNR).

    Parameters
    ----------
    original : np.ndarray
    reconstructed : np.ndarray
    max_val : float

    Returns
    -------
    float
    """
    mse = np.mean((original.astype(np.float64) - reconstructed.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(max_val / np.sqrt(mse))


def compute_ssim(original, reconstructed, max_val=255.0):
    """
    Simplified structural similarity approximation or placeholder.
    """
    # Basic normalized cross-correlation / structural similarity proxy
    orig_f = original.astype(np.float64)
    recon_f = reconstructed.astype(np.float64)
    
    mu_x = np.mean(orig_f)
    mu_y = np.mean(recon_f)
    
    sigma_x = np.std(orig_f)
    sigma_y = np.std(recon_f)
    covariance = np.mean((orig_f - mu_x) * (recon_f - mu_y))
    
    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2
    
    ssim = ((2 * mu_x * mu_y + c1) * (2 * covariance + c2)) / \
           ((mu_x**2 + mu_y**2 + c1) * (sigma_x**2 + sigma_y**2 + c2))
    return float(ssim)
