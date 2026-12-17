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
    Proto m : -log  exp(q·c_s/φ_s) / Σ_j exp(q·c_j/φ_j)       s = cụm của mẫu (từ E-step), j chạy trên các cột được chọn
    loss    = InfoNCE + (1/M) Σ_m Proto m

    φ_j là nồng độ của TỪNG prototype (vector K_m phần tử) chia vào độ tương đồng: cụm lỏng (φ lớn)
    bị giảm độ tương đồng -> kéo mẫu về gần prototype hơn; cụm chặt thì ngược lại.

[LƯU Ý] reference giữ positive trùng; full dùng mỗi centroid một lần.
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
        mode: str = "reference",
        num_negatives: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Số hạng prototype của ProtoNCE: trung bình CE trên M mức K.
    q: (B, D) hoặc (V, B, D) dùng chung tập negative, đã L2-chuẩn hóa, có gradient.
    protos[m]: (K_m, D) | cluster_ids[m]: (B,) long | densities[m]: (K_m,) φ theo từng prototype.
    Trả về (loss, acc), acc không gradient.
    """
    if mode not in ("reference", "full") or num_negatives < 0:
        raise ValueError("Expected reference/full mode and nonnegative num_negatives")
    if not protos or len(protos) != len(cluster_ids) or len(protos) != len(densities):
        raise ValueError("Expected matching nonempty clustering levels")
    loss = q.new_zeros(())
    acc = q.new_zeros(())
    for c, ids, phi in zip(protos, cluster_ids, densities):
        targets = ids
        if mode == "reference":
            # Salesforce PCL: one column per sample, even for repeated IDs.
            available = torch.ones(len(c), dtype=torch.bool, device=c.device)
            available[ids] = False
            negatives = available.nonzero(as_tuple=True)[0]
            if len(negatives) > num_negatives:
                order = torch.randperm(len(negatives), device=c.device)
                negatives = negatives[order[:num_negatives]]
            selected = torch.cat((ids, negatives))
            c, phi = c[selected], phi[selected]
            targets = torch.arange(len(ids), device=q.device)
        logits = (q @ c.t()) / phi.clamp_min(torch.finfo(phi.dtype).eps)
        targets = targets.expand(logits.shape[:-1]).reshape(-1)
        logits = logits.reshape(-1, logits.size(-1))
        loss = loss + F.cross_entropy(logits, targets)
        with torch.no_grad():
            acc = acc + (logits.argmax(dim=1) == targets).float().mean()
    m = len(protos)
    return loss / m, acc / m

class ProtoNCELoss(nn.Module):
    def __init__(self, tau: float = 0.2, mode: str = "reference"):
        super().__init__()
        self.mode = mode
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
        loss_proto, proto_acc = prototype_nce(
            q, protos, cluster_ids, densities, self.mode, queue.size(0)
        )

        loss = loss_inst + loss_proto
        return loss, {
            "loss_inst": loss_inst.detach(), "loss_proto": loss_proto.detach(),
            "inst_acc": inst_acc, "proto_acc": proto_acc.detach(),
        }
