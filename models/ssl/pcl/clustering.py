"""
===============================================================================
MODULE: PCL CLUSTERING — E-STEP (k-means + ước lượng nồng độ φ)
===============================================================================
Đặt file tại: models/ssl/pcl/clustering.py

VAI TRÒ (E-step, Section 3.2-3.3 của bài báo PCL)
    Nhận embedding L2-chuẩn hóa (N, D) của TOÀN BỘ dữ liệu (từ momentum encoder), rồi với mỗi số cụm K_m:
        1. k-means -> centroid (prototype) và nhãn cụm của từng mẫu
        2. nồng độ φ của từng cụm (Eq. 12):   φ = mean_z ||v'_z - c||_2 / log(Z + α)
        3. chuẩn hóa φ của cả bộ prototype sao cho trung bình = τ

    Không dùng faiss: k-means viết bằng PyTorch (khoảng cách theo khối), chạy trên GPU.
    Với N ~ 10k-45k và K <= ~1000 mỗi lần chạy chỉ vài trăm mili-giây.

[ĐỐI CHIẾU] Hàm run_kmeans() trong main_pcl.py của salesforce/PCL:
    - φ dùng khoảng cách L2 (KHÔNG bình phương) trung bình tới centroid chưa chuẩn hóa;
    - cụm có <= 1 điểm lấy φ = max φ; φ cắt về [P10, P90]; rồi φ = τ * φ / mean(φ);
    - centroid được L2-chuẩn hóa SAU khi tính φ, và dùng bản chuẩn hóa trong loss.
===============================================================================
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class ClusterResult:
    num_clusters: int
    centroids: torch.Tensor   # (K, D)  L2-chuẩn hóa — dùng trong loss
    assignments: torch.Tensor  # (N,)   nhãn cụm của từng mẫu (long)
    density: torch.Tensor     # (K,)   φ đã chuẩn hóa (trung bình = τ)
    sizes: torch.Tensor       # (K,)   số mẫu mỗi cụm


# =============================================================================
# 1. K-MEANS
# =============================================================================
@torch.no_grad()
def _assign(x: torch.Tensor, centroids: torch.Tensor, chunk: int = 8192) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Gán mỗi điểm vào centroid gần nhất (khoảng cách L2), xử lý theo khối để tiết kiệm bộ nhớ.
    Returns:
        assign : (N,) long
        dist   : (N,) khoảng cách L2 (không bình phương) tới centroid được gán
    """
    c_sq = (centroids ** 2).sum(dim=1)  # (K,)
    assigns, dists = [], []
    for start in range(0, x.shape[0], chunk):
        xb = x[start:start + chunk]
        d2 = (xb ** 2).sum(dim=1, keepdim=True) - 2.0 * (xb @ centroids.t()) + c_sq.unsqueeze(0)
        d2_min, idx = d2.min(dim=1)
        assigns.append(idx)
        dists.append(d2_min.clamp_min(0.0).sqrt())
    return torch.cat(assigns), torch.cat(dists)


@torch.no_grad()
def kmeans(x: torch.Tensor, k: int, n_iters: int = 20, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """
    K-means (Lloyd), khởi tạo bằng k điểm ngẫu nhiên. Cụm rỗng được gán lại bằng điểm ngẫu nhiên.
    Args:
        x : (N, D) float32 trên cùng device với kết quả.
    Returns:
        centroids : (K, D) chưa chuẩn hóa.
    """
    n = x.shape[0]
    k = min(k, n)
    init = torch.randperm(n, generator=generator)[:k].to(x.device)  # randperm trên CPU để dùng generator CPU
    centroids = x[init].clone()

    for _ in range(n_iters):
        assign, _ = _assign(x, centroids)
        sums = torch.zeros_like(centroids).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k).to(x.dtype)
        new_centroids = sums / counts.clamp_min(1.0).unsqueeze(1)

        empty = counts == 0
        n_empty = int(empty.sum())
        if n_empty > 0:
            repl = torch.randint(0, n, (n_empty,), generator=generator).to(x.device)
            new_centroids[empty] = x[repl]
        centroids = new_centroids
    return centroids


# =============================================================================
# 2. NỒNG ĐỘ φ (Eq. 12)
# =============================================================================
@torch.no_grad()
def compute_density(
        assign: torch.Tensor,
        dist: torch.Tensor,
        k: int,
        tau: float,
        alpha: float,
        clamp_percentiles: Optional[Sequence[float]] = (10, 90),
) -> torch.Tensor:
    """
    φ_c = mean_{z in c} ||v'_z - c||_2 / log(Z_c + α), rồi chuẩn hóa để trung bình = τ.
    φ nhỏ  = cụm chặt (nồng độ cao); φ lớn = cụm lỏng.
    """
    counts = torch.bincount(assign, minlength=k)
    sum_d = torch.zeros(k, device=dist.device, dtype=dist.dtype).index_add_(0, assign, dist)
    mean_d = sum_d / counts.clamp_min(1).to(dist.dtype)
    phi = mean_d / torch.log(counts.to(dist.dtype) + alpha)

    # Cụm chỉ có <= 1 điểm: không ước lượng được -> dùng giá trị lớn nhất của các cụm còn lại
    small = counts <= 1
    if bool((~small).any()):
        phi[small] = phi[~small].max()
    else:
        phi = torch.ones_like(phi)

    if clamp_percentiles is not None and k > 1:
        lo = torch.quantile(phi, clamp_percentiles[0] / 100.0).item()
        hi = torch.quantile(phi, clamp_percentiles[1] / 100.0).item()
        phi = phi.clamp(min=lo, max=hi)

    if tau <= 0:
        raise ValueError("tau must be positive")
    # Zero spread: a uniform floor gives exactly tau if all clusters collapse.
    phi = phi.clamp_min(torch.finfo(phi.dtype).eps)
    return tau * (phi / phi.mean())


# =============================================================================
# 3. E-STEP: CHẠY K-MEANS CHO NHIỀU MỨC K
# =============================================================================
@torch.no_grad()
def run_kmeans(
        features: torch.Tensor,
        num_clusters: Sequence[int],
        tau: float = 0.2,
        alpha: float = 10.0,
        n_iters: int = 20,
        seed: int = 0,
        clamp_percentiles: Optional[Sequence[float]] = (10, 90),
        n_init: int = 5,
) -> List[ClusterResult]:
    """
    Args:
        features     : (N, D) embedding của toàn bộ dữ liệu (momentum encoder, eval).
        num_clusters : danh sách K_m (over-clustering nhiều mức).
    Returns:
        Danh sách ClusterResult, cùng thứ tự với num_clusters.
    """
    if n_init < 1:
        raise ValueError("n_init must be positive")
    x = F.normalize(features.float(), dim=1)
    gen = torch.Generator()
    gen.manual_seed(seed)

    results = []
    for k in num_clusters:
        k = int(min(max(k, 1), x.shape[0]))
        # Like FAISS nredo: keep the run with lowest squared L2 distortion.
        best = None
        for _ in range(n_init):
            centers = kmeans(x, k, n_iters=n_iters, generator=gen)
            labels, distances = _assign(x, centers)
            inertia = distances.square().sum().item()
            if best is None or inertia < best[0]:
                best = (inertia, centers, labels, distances)
        _, centroids_raw, assign, dist = best
        density = compute_density(assign, dist, k, tau, alpha, clamp_percentiles)
        results.append(ClusterResult(
            num_clusters=k,
            centroids=F.normalize(centroids_raw, dim=1),
            assignments=assign,
            density=density,
            sizes=torch.bincount(assign, minlength=k),
        ))
    return results


# =============================================================================
# 4. THỐNG KÊ THEO DÕI (tương tự entropy sử dụng cụm của SwAV)
# =============================================================================
@torch.no_grad()
def cluster_stats(res: ClusterResult) -> Dict[str, float]:
    """
    entropy_ratio : entropy phân phối kích thước cụm / ln K  (gần 1 = các cụm đều, thấp = lệch / sụp cụm)
    size_min/max  : kích thước cụm nhỏ nhất / lớn nhất
    num_empty     : số cụm rỗng
    phi_min/max   : khoảng φ sau chuẩn hóa
    """
    sizes = res.sizes.float()
    p = sizes / sizes.sum()
    entropy = -(p * torch.log(p + 1e-12)).sum().item()
    return {
        "num_clusters": res.num_clusters,
        "entropy_ratio": entropy / math.log(res.num_clusters) if res.num_clusters > 1 else 1.0,
        "size_min": int(res.sizes.min()),
        "size_max": int(res.sizes.max()),
        "num_empty": int((res.sizes == 0).sum()),
        "phi_min": float(res.density.min()),
        "phi_max": float(res.density.max()),
    }


# =============================================================================
# SELF-TEST: python models/ssl/pcl/clustering.py
# =============================================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    n_per, d, tau = 300, 16, 0.2
    centers = F.normalize(torch.randn(3, d), dim=1)
    x = torch.cat([centers[i] + 0.05 * torch.randn(n_per, d) for i in range(3)])
    x = F.normalize(x, dim=1)

    results = run_kmeans(x, [3, 9], tau=tau, alpha=10.0, n_iters=20, seed=0)
    for res in results:
        k = res.num_clusters
        assert res.centroids.shape == (k, d)
        assert res.assignments.shape == (x.shape[0],)
        assert int(res.sizes.sum()) == x.shape[0], "tổng kích thước cụm phải bằng N"
        assert torch.allclose(res.centroids.norm(dim=1), torch.ones(k), atol=1e-5), "centroid phải L2-chuẩn hóa"
        assert torch.isfinite(res.density).all() and (res.density > 0).all()
        assert abs(res.density.mean().item() - tau) < 1e-4, "φ trung bình phải bằng τ"
        print(f"K={k:>2} OK | {cluster_stats(res)}")
    print("✅ clustering OK")