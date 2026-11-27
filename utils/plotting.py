"""
===============================================================================
UTILS: VẼ BIỂU ĐỒ HUẤN LUYỆN
===============================================================================
- PlottingUtils: class gom các hàm vẽ biểu đồ theo từng phương pháp.
  + plot_tstcc_loss_history: TS-TCC (loss_total / loss_tc / loss_cc + tỉ lệ TC/CC).
  + plot_crosshar_loss_history: CrossHAR (loss total / L_m / L_r, vạch Stage B).
  + (sau này) plot_supervised_loss_history, ...
===============================================================================
"""

from pathlib import Path
import matplotlib.pyplot as plt


class PlottingUtils:
    """Gom các hàm vẽ biểu đồ huấn luyện. Gọi trực tiếp qua class (static method)."""

    @staticmethod
    def plot_tstcc_loss_history(history: list, save_path: Path, title: str):
        """
        Vẽ biểu đồ loss + tỉ lệ TC/CC theo epoch cho TS-TCC.

        Args:
            history: list các dict {"epoch", "loss_total", "loss_tc", "loss_cc", "grad_norm"}
            save_path: đường dẫn file PNG đầu ra
            title: tiêu đề biểu đồ
        """
        epochs = [h["epoch"] for h in history]
        loss_total = [h["loss_total"] for h in history]
        loss_tc = [h["loss_tc"] for h in history]
        loss_cc = [h["loss_cc"] for h in history]
        tc_cc_ratio = [tc / (cc + 1e-8) for tc, cc in zip(loss_tc, loss_cc)]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

        ax1.plot(epochs, loss_total, label="Total Loss", color="#1f77b4", linewidth=2.0)
        ax1.plot(epochs, loss_tc, label="Temporal Contrasting (TC)", color="#ff7f0e", linestyle="--")
        ax1.plot(epochs, loss_cc, label="Contextual Contrasting (CC)", color="#2ca02c", linestyle=":")
        ax1.set_title(f"Pretraining Convergence: {title}", fontsize=12, fontweight="bold")
        ax1.set_ylabel("Loss Value", fontsize=10)
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend(fontsize=9)

        ax2.plot(epochs, tc_cc_ratio, label="Ratio (TC / CC)", color="#9467bd", linewidth=1.5)
        ax2.axhline(y=1.0, color="gray", linestyle="-.", alpha=0.6)
        ax2.set_title("Balance Dynamics: TC / CC Ratio", fontsize=11)
        ax2.set_xlabel("Epoch", fontsize=10)
        ax2.set_ylabel("Ratio", fontsize=10)
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend(fontsize=9)

        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()
        print(f"📈 Đã lưu biểu đồ phân tích loss tại: {save_path}")

    @staticmethod
    def plot_crosshar_loss_history(history: list, save_path: Path, title: str, warmup_msm_epochs: int):
        """
        Vẽ biểu đồ hội tụ pretrain CrossHAR (Sequential Updating).

        Args:
            history: list các dict {"epoch", "train_loss_total", "val_loss_total",
                     "val_loss_m", "val_loss_r", ...}
            save_path: đường dẫn file PNG đầu ra
            title: tiêu đề biểu đồ
            warmup_msm_epochs: số epoch Stage A (vạch phân cách Stage B)
        """
        epochs_idx = [h["epoch"] for h in history]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

        ax1.plot(epochs_idx, [h["train_loss_total"] for h in history], label="Train Total", color="blue", lw=2)
        ax1.plot(epochs_idx, [h["val_loss_total"] for h in history], label="Val Total", color="red", linestyle="--", lw=2)
        ax1.axvline(x=warmup_msm_epochs, color="gray", linestyle="-.", label="Stage B Start")
        ax1.set_title(f"CrossHAR Sequential Pretraining Convergence: {title}", fontweight="bold")
        ax1.set_ylabel("Total Loss")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend()

        ax2.plot(epochs_idx, [h["val_loss_m"] for h in history], label="Val L_m (Reconstruction)", color="green", lw=1.8)
        ax2.plot(epochs_idx, [h["val_loss_r"] for h in history], label="Val L_r (Contrastive)", color="purple", lw=1.8)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Component Losses")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()
        print(f"📈 Đã lưu biểu đồ lịch sử loss tại: {save_path}")

    # -------------------------------------------------------------------------
    # Sau này thêm các hàm plot khác ở đây, ví dụ:
    #
    # @staticmethod
    # def plot_supervised_loss_history(history: list, save_path: Path, title: str):
    #     ...
    # -------------------------------------------------------------------------