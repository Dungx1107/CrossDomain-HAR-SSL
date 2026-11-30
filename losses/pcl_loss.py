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

def prototype_nce(
        q: torch.Tensor,
        protos: Sequence[torch.Tensor],
        cluster_ids: Sequence[torch.Tensor],
        densities: Sequence[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Số hạng prototype của ProtoNCE: trung bình CE trên M mức K.
    q: (B, D) đã L2-chuẩn hóa, có gradient.
    protos[m]: (K_m, D) | cluster_ids[m]: (B,) long | densities[m]: (K_m,) φ theo từng prototype.
    Trả về (loss, acc), acc không gradient.
    """
    loss = q.new_zeros(())
    acc = q.new_zeros(())
    for c, ids, phi in zip(protos, cluster_ids, densities):
        logits = (q @ c.t()) / phi.unsqueeze(0)
        loss = loss + F.cross_entropy(logits, ids)
        with torch.no_grad():
            acc = acc + (logits.argmax(dim=1) == ids).float().mean()
    m = len(protos)
    return loss / m, acc / m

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
        loss_proto, proto_acc = prototype_nce(q, protos, cluster_ids, densities)

        loss = loss_inst + loss_proto
        return loss, {
            "loss_inst": loss_inst.detach(), "loss_proto": loss_proto.detach(),
            "inst_acc": inst_acc, "proto_acc": proto_acc.detach(),
        }
