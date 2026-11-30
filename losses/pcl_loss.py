"""
===============================================================================
MODULE: PCL LOSS — ProtoNCE = InfoNCE + (1/M) * Σ_m CE(prototype m)
===============================================================================
Đặt file tại: losses/pcl_loss.py

File này KHÔNG chứa tham số học được, không biết gì về backbone hay k-means.

KÝ HIỆU
    B = batch | D = chiều nhúng | Q = queue | M = số mức K | K_m = số cụm của mức m

CÔNG THỨC (Eq. 11 của bài báo)
    InfoNCE : -log  exp(q·k+/τ) / ( exp(q·k+/τ) + Σ_{j in queue} exp(q·k_j/τ) )
    Proto m : -log  exp(q·c_s/φ_s) / Σ_j exp(q·c_j/φ_j)       s = cụm của mẫu (từ E-step), j chạy trên MỌI prototype của mức m
    loss    = InfoNCE + (1/M) Σ_m Proto m

    φ_j là nồng độ của TỪNG prototype (vector K_m phần tử) chia vào độ tương đồng: cụm lỏng (φ lớn)
    bị giảm độ tương đồng -> kéo mẫu về gần prototype hơn; cụm chặt thì ngược lại.

[LƯU Ý] Bài báo lấy mẫu r prototype âm; ở đây K_m nhỏ hơn r rất nhiều nên dùng TOÀN BỘ prototype.
[LƯU Ý] q, k, prototype đều đã L2-chuẩn hóa, nên tích vô hướng chính là cosine.
===============================================================================
"""

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProtoNCELoss(nn.Module):
    def __init__(self, tau: float = 0.2):
        super().__init__()
        self.tau = tau  # nhiệt độ InfoNCE

    def forward(
            self,
            q: torch.Tensor,
            k: torch.Tensor,
            queue: torch.Tensor,
            protos: Optional[Sequence[torch.Tensor]] = None,
            cluster_ids: Optional[Sequence[torch.Tensor]] = None,
            densities: Optional[Sequence[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            q           : (B, D) embedding query, CÓ gradient.
            k           : (B, D) embedding key (momentum), không gradient.
            queue       : (Q, D) key âm bản.
            protos      : list M tensor (K_m, D) centroid đã L2-chuẩn hóa. None = pha warm-up (chỉ InfoNCE).
            cluster_ids : list M tensor (B,) long, nhãn cụm của các mẫu trong batch ở từng mức.
            densities   : list M tensor (K_m,) nồng độ φ của từng prototype.
        Returns:
            loss  : scalar, có gradient.
            parts : dict các tensor không gradient để log: loss_inst, loss_proto, inst_acc, proto_acc.
        """
        batch = q.shape[0]

        # ---- InfoNCE: positive = key cùng mẫu, negative = toàn bộ queue --------------
        l_pos = (q * k.detach()).sum(dim=1, keepdim=True)   # (B, 1)
        l_neg = q @ queue.detach().t()                      # (B, Q)
        logits = torch.cat([l_pos, l_neg], dim=1) / self.tau
        labels = torch.zeros(batch, dtype=torch.long, device=q.device)  # positive luôn ở cột 0
        loss_inst = F.cross_entropy(logits, labels)
        with torch.no_grad():
            inst_acc = (logits.argmax(dim=1) == 0).float().mean()

        if not protos:
            zero = q.new_zeros(())
            return loss_inst, {
                "loss_inst": loss_inst.detach(), "loss_proto": zero,
                "inst_acc": inst_acc, "proto_acc": zero,
            }

        # ---- Proto terms: mỗi mức K_m một cross-entropy trên prototype --------------
        loss_proto = q.new_zeros(())
        proto_acc = q.new_zeros(())
        for c, ids, phi in zip(protos, cluster_ids, densities):
            logits_p = (q @ c.t()) / phi.unsqueeze(0)       # (B, K_m); φ theo TỪNG prototype
            loss_proto = loss_proto + F.cross_entropy(logits_p, ids)
            with torch.no_grad():
                proto_acc = proto_acc + (logits_p.argmax(dim=1) == ids).float().mean()
        num_levels = len(protos)
        loss_proto = loss_proto / num_levels
        proto_acc = proto_acc / num_levels

        loss = loss_inst + loss_proto
        return loss, {
            "loss_inst": loss_inst.detach(), "loss_proto": loss_proto.detach(),
            "inst_acc": inst_acc, "proto_acc": proto_acc.detach(),
        }


# =============================================================================
# SELF-TEST: python losses/pcl_loss.py
# =============================================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    B, D, Q = 16, 8, 64
    q = F.normalize(torch.randn(B, D), dim=1).requires_grad_(True)
    k = F.normalize(torch.randn(B, D), dim=1)
    queue = F.normalize(torch.randn(Q, D), dim=1)
    crit = ProtoNCELoss(tau=0.2)

    # Test 1: warm-up (không prototype) = chỉ InfoNCE
    loss, parts = crit(q, k, queue)
    assert torch.isfinite(loss) and parts["loss_proto"].item() == 0.0
    loss.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    print(f"Test 1 OK | warm-up loss={loss.item():.4f}")

    # Test 2: có 2 mức prototype, φ theo từng prototype
    q.grad = None
    protos = [F.normalize(torch.randn(5, D), dim=1), F.normalize(torch.randn(11, D), dim=1)]
    ids = [torch.randint(0, 5, (B,)), torch.randint(0, 11, (B,))]
    phis = [torch.full((5,), 0.2), torch.full((11,), 0.2)]
    loss, parts = crit(q, k, queue, protos, ids, phis)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(q.grad).all()
    assert abs(loss.item() - (parts["loss_inst"].item() + parts["loss_proto"].item())) < 1e-5
    print(f"Test 2 OK | loss={loss.item():.4f} (inst={parts['loss_inst'].item():.4f}, proto={parts['loss_proto'].item():.4f})")

    # Test 3: key và queue không nhận gradient
    k2 = k.clone().requires_grad_(True)
    queue2 = queue.clone().requires_grad_(True)
    crit(q.detach().requires_grad_(True), k2, queue2)[0].backward()
    assert k2.grad is None and queue2.grad is None
    print("Test 3 OK | k và queue không có gradient")
    print("✅ pcl_loss OK")