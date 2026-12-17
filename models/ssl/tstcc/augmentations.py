"""
===============================================================================
MODULE: TIME-SERIES DATA AUGMENTATION CHO TS-TCC
===============================================================================
Mã nguồn đối chiếu trực tiếp từ file `augmentations.py` của repository chính thức:
    emadeldeen24/TS-TCC (IJCAI 2021)
===============================================================================
"""

import numpy as np
import torch


def jitter(x: np.ndarray, sigma: float = 0.8) -> np.ndarray:
    """
    Thêm nhiễu trắng Gaussian vào tín hiệu theo chuẩn TS-TCC gốc (sigma=0.8).
    """
    noise = np.random.normal(loc=0.0, scale=sigma, size=x.shape)
    return x + noise


def scaling(x: np.ndarray, sigma: float = 1.1) -> np.ndarray:
    """
    Co giãn biên độ tín hiệu với loc=2.0 và sigma=1.1 theo chuẩn TS-TCC gốc.
    Nhận tensor (C, T) hoặc (B, C, T).
    """
    is_2d = (x.ndim == 2)
    if is_2d:
        x = x[np.newaxis, ...]  # (1, C, T)

    B, C, T = x.shape
    factor = np.random.normal(loc=2.0, scale=sigma, size=(B, T))

    # factor shape (B, 1, T) nhân dọc theo channels C
    scaled_x = x * factor[:, np.newaxis, :]

    if is_2d:
        scaled_x = scaled_x.squeeze(0)

    return scaled_x

def permutation(
        x: np.ndarray, max_segments: int = 5, seg_mode: str = "random",
        *, nonempty_segments: bool = False,
) -> np.ndarray:
    """
    Hoán vị trật tự các đoạn thời gian.
    Áp dụng đồng bộ cho TẤT CẢ các kênh cảm biến.
    Giả định x có layout (C, T) hoặc (B, C, T).
    """
    is_2d = (x.ndim == 2)
    if is_2d:
        x = x[np.newaxis, ...]  # (1, C, T)

    B, C, T = x.shape
    orig_steps = np.arange(T)
    segment_limit = min(max_segments, T) if nonempty_segments else max_segments
    num_segs = np.random.randint(1, segment_limit + 1, size=B)
    ret = np.zeros_like(x)

    for i in range(B):
        if num_segs[i] > 1:
            if seg_mode == "random":
                candidates = np.arange(1, T) if nonempty_segments else T - 2
                n_splits = num_segs[i] - 1 if nonempty_segments else min(num_segs[i] - 1, T - 2)
                if n_splits > 0:
                    split_points = np.random.choice(candidates, n_splits, replace=False)
                    split_points.sort()
                    splits = np.split(orig_steps, split_points)
                else:
                    splits = [orig_steps]
            else:
                splits = np.array_split(orig_steps, num_segs[i])

            # Xáo trộn thứ tự các đoạn
            perm_order = np.random.permutation(len(splits))
            shuffled_splits = [splits[k] for k in perm_order]
            warp = np.concatenate(shuffled_splits).ravel()

            # Dùng np.take để tránh advanced-indexing đảo trục
            ret[i] = np.take(x[i], warp, axis=-1)
        else:
            ret[i] = x[i]

    if is_2d:
        ret = ret.squeeze(0)

    return ret

class TS_TCC_Augmentation:
    def __init__(
        self,
        jitter_scale_ratio: float = 1.1,
        jitter_ratio: float = 0.8,
        max_seg: int = 5
    ):
        self.jitter_scale_ratio = jitter_scale_ratio
        self.jitter_ratio = jitter_ratio
        self.max_seg = max_seg

    def weak_transform(self, x: np.ndarray) -> np.ndarray:
        return scaling(x, sigma=self.jitter_scale_ratio)

    def strong_transform(self, x: np.ndarray) -> np.ndarray:
        x_perm = permutation(x, max_segments=self.max_seg)
        x_strong = jitter(x_perm, sigma=self.jitter_ratio)
        return x_strong

    def __call__(self, x):
        if isinstance(x, torch.Tensor):
            x_numpy = x.detach().cpu().numpy()
        else:
            x_numpy = np.array(x)

        # Đảm bảo nếu đưa vào (T, C) = (128, 6) thì đảo thành (6, 128)
        if x_numpy.ndim == 2 and x_numpy.shape[0] == 128 and x_numpy.shape[1] == 6:
            x_numpy = x_numpy.T

        x_w = self.weak_transform(x_numpy.copy())
        x_s = self.strong_transform(x_numpy.copy())

        return (
            torch.from_numpy(x_w).float(),
            torch.from_numpy(x_s).float()
        )


# =============================================================================
# FFT AUGMENTATION (Zou et al., 2022 - cải tiến #1)
# =============================================================================

def fft_scale_warp(
    x: np.ndarray,
    alpha: float = 0.5,
    scale_loc: float = 2.0,
    scale_sigma: float = 1.1,
) -> np.ndarray:
    """
    Biến đổi trong MIỀN TẦN SỐ: rFFT -> scale -> warp -> irFFT.
    Nhận (C, T) hoặc (B, C, T); mỗi mẫu một bộ tham số ngẫu nhiên riêng,
    dùng chung cho mọi kênh của mẫu đó (giữ quan hệ giữa các trục cảm biến).

        scale: nhân phổ với hệ số N(scale_loc, scale_sigma) theo từng bin tần số
               (cùng kiểu `scaling` của TS-TCC nhưng áp dụng trên phổ).
        warp : lấy mẫu lại trục tần số bằng ánh xạ đơn điệu cố định hai đầu
               (DC và Nyquist giữ nguyên), bước nhảy ~ Beta(alpha, alpha).
    """
    is_2d = (x.ndim == 2)
    if is_2d:
        x = x[np.newaxis, ...]

    B, C, T = x.shape
    spec = np.fft.rfft(x, axis=-1)          # (B, C, F) complex
    n_freq = spec.shape[-1]
    grid = np.arange(n_freq)
    out = np.empty((B, C, T), dtype=np.float64)

    for i in range(B):
        s = spec[i] * np.random.normal(scale_loc, scale_sigma, size=n_freq)[None, :]

        if n_freq > 2:
            steps = np.random.beta(alpha, alpha, size=n_freq - 1) + 1e-8
            pos = np.concatenate([[0.0], np.cumsum(steps)])
            pos = pos / pos[-1] * (n_freq - 1)  # đơn điệu, pos[0]=0, pos[-1]=F-1
            s = np.stack([
                np.interp(pos, grid, s[c].real) + 1j * np.interp(pos, grid, s[c].imag)
                for c in range(C)
            ])

        out[i] = np.fft.irfft(s, n=T, axis=-1)

    return out[0] if is_2d else out


class TS_TCC_FFT_Augmentation:
    """
    Cặp view của bài báo: (weak, FFT).
        weak: chỉ cộng nhiễu Gauss.
        FFT : permutation (tối đa max_seg đoạn) -> scale + warp trong miền tần số.
    """

    def __init__(
        self,
        max_seg: int = 8,
        alpha: float = 0.5,
        scale_loc: float = 2.0,
        scale_sigma: float = 1.1,
        jitter_ratio: float = 0.8,
    ):
        self.max_seg = max_seg
        self.alpha = alpha
        self.scale_loc = scale_loc
        self.scale_sigma = scale_sigma
        self.jitter_ratio = jitter_ratio

    def weak_transform(self, x: np.ndarray) -> np.ndarray:
        return jitter(x, sigma=self.jitter_ratio)

    def fft_transform(self, x: np.ndarray) -> np.ndarray:
        x_perm = permutation(x, max_segments=self.max_seg, nonempty_segments=True)
        return fft_scale_warp(
            x_perm, alpha=self.alpha, scale_loc=self.scale_loc, scale_sigma=self.scale_sigma
        )

    def __call__(self, x):
        if isinstance(x, torch.Tensor):
            x_numpy = x.detach().cpu().numpy()
        else:
            x_numpy = np.array(x)

        # Đảm bảo (T, C) = (128, 6) được đảo thành (6, 128)
        if x_numpy.ndim == 2 and x_numpy.shape[0] == 128 and x_numpy.shape[1] == 6:
            x_numpy = x_numpy.T

        x_w = self.weak_transform(x_numpy.copy())
        x_f = self.fft_transform(x_numpy.copy())

        return (
            torch.from_numpy(x_w).float(),
            torch.from_numpy(x_f).float()
        )


def build_augmentation(
    aug_mode: str = "original",
    max_seg: int = 8,
    alpha: float = 0.5,
    scale_loc: float = 2.0,
    scale_sigma: float = 1.1,
    jitter_ratio: float = 0.8,
):
    """
    Factory chọn pipeline tăng cường cho ContrastiveDatasetWrapper.
        'original': TS_TCC_Augmentation (weak=scaling, strong=permutation+jitter)
        'fft'     : TS_TCC_FFT_Augmentation (weak=jitter, FFT view)
    """
    if aug_mode == "original":
        return TS_TCC_Augmentation()
    if aug_mode == "fft":
        return TS_TCC_FFT_Augmentation(
            max_seg=max_seg, alpha=alpha, scale_loc=scale_loc,
            scale_sigma=scale_sigma, jitter_ratio=jitter_ratio,
        )
    raise ValueError(f"aug_mode không hợp lệ: '{aug_mode}' (chọn 'original' | 'fft')")
