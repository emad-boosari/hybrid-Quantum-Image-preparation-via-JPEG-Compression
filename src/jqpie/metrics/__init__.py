import numpy as np
from skimage.metrics import structural_similarity


def psnr(a, b):
    mse = np.mean((a.astype(float)-b)**2)
    return float(10*np.log10(255**2/mse)) if mse else float("inf")


def ssim(a, b):
    size = min(7, *a.shape)
    if size < 3:
        raise ValueError("SSIM requires at least 3 rows and columns")
    return float(structural_similarity(a, b, data_range=255, win_size=size if size%2 else size-1,
                                       gaussian_weights=False, use_sample_covariance=True))
