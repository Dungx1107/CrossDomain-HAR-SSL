"""
===============================================================================
MODULE: PCL DATASET WRAPPER
===============================================================================
Đặt file tại: datasets/pcl_dataset.py

Kế thừa ContrastiveDatasetWrapper (không sửa file gốc) và trả thêm CHỈ SỐ MẪU:
    (x_weak, x_strong, idx)

Vì sao cần idx: nhãn cụm do E-step tính CHO TOÀN BỘ dữ liệu theo thứ tự dataset,
trong M-step phải tra ngược nhãn cụm của các mẫu trong batch bằng idx.

Ngoài ra cung cấp raw_samples(): toàn bộ mẫu GỐC (không augmentation) để E-step trích đặc trưng
(tương ứng "center-crop" của bài báo).
===============================================================================
"""

import torch

from datasets.contrastive_dataset import ContrastiveDatasetWrapper


class PCLDatasetWrapper(ContrastiveDatasetWrapper):
    def __getitem__(self, idx: int):
        x_weak, x_strong = super().__getitem__(idx)
        return x_weak, x_strong, idx

    def raw_samples(self) -> torch.Tensor:
        """Toàn bộ mẫu gốc (N, C, T) float32, cùng thứ tự với idx."""
        x = self.samples
        if x.ndim == 3 and x.shape[1] == 128 and x.shape[2] == 6:  # (N, T, C) -> (N, C, T), như pipeline augmentation
            x = x.permute(0, 2, 1)
        return x.contiguous()