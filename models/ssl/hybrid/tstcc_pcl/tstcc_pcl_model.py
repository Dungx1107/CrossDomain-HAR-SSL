"""
===============================================================================
MODULE: TS-TCC x PCL HYBRID MODEL
===============================================================================
Đặt file tại: models/ssl/hybrid/tstcc_pcl/tstcc_pcl_model.py

Luồng (song song với tstcc_swav_model.py):
    x_weak, x_strong (B, 6, 128)
        -> Encoder                 -> z_w, z_s           (B, 128, T')
        -> TC 2 chiều (t độc lập)     -> loss_tc, c_w, c_s  (B, ctx_dim)   [chưa L2-norm]
        -> NT-Xent(c_w, c_s)       -> loss_cc            (số hạng instance, = CC của TS-TCC)
        -> L2-normalize ec_w, ec_s ; prototype k-means (centroid, φ, nhãn cụm từ E-step)
        -> prototype_nce           -> loss_proto         (ProtoNCE: cả 2 view dự đoán cụm của MẪU GỐC)
    loss_total = λ_tc·loss_tc + λ_cc·loss_cc + λ_proto·loss_proto

KHÁC SwAV hybrid
    - Prototype KHÔNG học bằng gradient: là centroid k-means tính offline mỗi epoch (E-step) trên context
      embedding của toàn bộ mẫu GỐC; model chỉ nhận chúng làm đầu vào của forward.
    - Không có momentum encoder / queue (TS-TCC vốn là siamese dùng chung encoder): E-step dùng chính model
      hiện tại ở chế độ eval. Số hạng instance là NT-Xent trong batch thay cho InfoNCE queue.

[LƯU Ý] E-step dùng `context_embed()` với mốc cắt cố định t = T' - K - 1 (nhìn quá khứ dài nhất), còn lúc train
        t ngẫu nhiên trong [min_t, T' - K - 1].
===============================================================================
"""

from typing import Optional, Sequence

import torch
import torch.nn as nn
from models.ssl.tstcc.settings import resolve_tc_timesteps
import torch.nn.functional as F

from models.encoders.tstcc_encoder import TSTCCEncoder
from models.ssl.tstcc.tc import TC
from losses.nt_xent import NTXentLoss
from losses.pcl_loss import prototype_nce


class TSTCCPCLModel(nn.Module):
    def __init__(
        self,
        encoder: nn.Module = None,
        in_channels: int = 6,
        feature_dim: int = 128,
        timesteps: Optional[int] = None,
        tc_hidden_dim: int = 64,
        tc_depth: int = 4,
        tc_heads: int = 4,
        tc_mlp_dim: int = 64,
        lambda_tc: float = 1.0,
        lambda_cc: float = 0.7,
        lambda_proto: float = 1.0,
        cc_temperature: float = 0.2,
        min_t: int = 0,
        proto_mode: str = "reference",
        proto_negatives: int = 4096,
    ):
        """
        lambda_cc   : > 0 giữ số hạng instance NT-Xent (mặc định 0.7 như TS-TCC); 0 để ablation.
        lambda_proto: trọng số số hạng prototype (chỉ có tác dụng khi forward nhận prototype).
        min_t       : mốc t nhỏ nhất của TC.
        """
        super().__init__()
        self.lambda_tc = lambda_tc
        self.lambda_cc = lambda_cc
        self.lambda_proto = lambda_proto
        self.min_t = min_t
        self.proto_mode = proto_mode
        self.proto_negatives = proto_negatives

        self.encoder = encoder if encoder is not None else TSTCCEncoder(
            in_channels=in_channels, feature_dim=feature_dim, kernel_size=8, dropout=0.35,
        )
        timesteps = resolve_tc_timesteps(self.encoder, timesteps, in_channels)
        self.timesteps = timesteps

        self.tc = TC(
            final_out_channels=feature_dim,
            timesteps=timesteps,
            hidden_dim=tc_hidden_dim,
            depth=tc_depth,
            heads=tc_heads,
            mlp_dim=tc_mlp_dim,
        )
        # Chiều context lấy từ lớp Linear cuối của TC.projection_head (= feature_dim // 4)
        self.ctx_dim = self.tc.projection_head[-1].out_features

        self.nt_xent = NTXentLoss(temperature=cc_temperature) if lambda_cc > 0 else None

        # Thống kê giữ dạng tensor GPU (không .item() -> không ép sync mỗi step)
        self.last_stats = {}

    # -------------------------------------------------------------------------
    @torch.no_grad()
    def context_embed(self, x: torch.Tensor, t_samples: Optional[int] = None) -> torch.Tensor:
        """
        Context embedding DETERMINISTIC (B, ctx_dim), L2-chuẩn hóa — dùng cho E-step.
        Mặc định mốc cắt t = T' - K - 1 (quá khứ dài nhất mà TC được phép nhìn).
        """
        z = F.normalize(self.encoder(x), dim=1)                                   # (B, F, T')
        t = t_samples if t_samples is not None else z.shape[2] - self.timesteps - 1
        c_t = self.tc.seq_transformer(z.transpose(1, 2)[:, :t + 1, :])   # (B, hidden)
        return F.normalize(self.tc.projection_head(c_t), dim=-1)

    # -------------------------------------------------------------------------
    def forward(
        self,
        x_weak: torch.Tensor,
        x_strong: torch.Tensor,
        protos: Optional[Sequence[torch.Tensor]] = None,
        cluster_ids: Optional[Sequence[torch.Tensor]] = None,
        densities: Optional[Sequence[torch.Tensor]] = None,
    ):
        """
        Args:
            x_weak, x_strong : (B, C, T)
            protos           : list M tensor (K_m, ctx_dim) centroid L2-chuẩn hóa; None = pha warm-up.
            cluster_ids      : list M tensor (B,) nhãn cụm của các mẫu trong batch (từ E-step, tra bằng idx).
            densities        : list M tensor (K_m,) φ theo từng prototype.
        Returns:
            loss_total, loss_tc, loss_cc, loss_proto   (loss_cc / loss_proto = 0 khi tắt / ở warm-up)
        """
        z_w = F.normalize(self.encoder(x_weak), dim=1)      # (B, F, T')
        z_s = F.normalize(self.encoder(x_strong), dim=1)

        # Independent draws; the two cutoffs can coincide.
        seq_len = z_w.shape[2]
        t_w, t_s = torch.randint(self.min_t, seq_len - self.timesteps, (2,)).tolist()

        loss_tc1, c_w, _ = self.tc(z_w, z_s, t_samples=t_w)
        loss_tc2, c_s, _ = self.tc(z_s, z_w, t_samples=t_s)
        loss_tc = loss_tc1 + loss_tc2

        zero = loss_tc.new_zeros(())
        loss_cc = self.nt_xent(c_w, c_s) if self.nt_xent is not None else zero

        loss_proto, proto_acc = zero, zero
        if protos:
            ec_w = F.normalize(c_w, dim=-1, p=2)
            ec_s = F.normalize(c_s, dim=-1, p=2)
            # Cả hai view đều phải dự đoán cụm của MẪU GỐC (nhãn cụm chung cho 2 view)
            loss_proto, proto_acc = prototype_nce(
                torch.stack((ec_w, ec_s)), protos, cluster_ids, densities,
                self.proto_mode, self.proto_negatives,
            )

        loss_total = (self.lambda_tc * loss_tc
                      + self.lambda_cc * loss_cc
                      + self.lambda_proto * loss_proto)

        self.last_stats = {"proto_acc": proto_acc.detach(), "t_samples": (t_w, t_s)}
        return loss_total, loss_tc, loss_cc, loss_proto