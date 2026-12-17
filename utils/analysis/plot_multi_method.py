import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_multi_methods(df: pd.DataFrame, target: str, k_shot: int | None, protocol: str):
    """
    Vẽ biểu đồ so sánh F1 của nhiều config (pp/backbone) trên cùng một miền đích.
    df: DataFrame chứa các cột ['config', 'class_name', 'f1']
    """
    if df.empty:
        print("⚠️ Không có dữ liệu cho lựa chọn này.")
        return

    plt.figure(figsize=(15, 6))

    # Trục X là Hành động, Hue (màu) là Tên Config (vd: pcl/standard)
    ax = sns.barplot(
        data=df,
        x="class_name",
        y="f1",
        hue="config",
        palette="Set2",
        edgecolor="black",
        linewidth=0.5
    )

    budget = "Tất cả shot khớp" if k_shot is None else f"{k_shot} shot"
    plt.title(f"F1 theo lớp — {target.upper()} | {budget} ({protocol})",
              fontsize=15, fontweight='bold')
    plt.xlabel("Hành động", fontsize=13)
    plt.ylabel("F1 Score (%)", fontsize=13)
    plt.ylim(0, 105)

    # Đưa Legend ra ngoài
    plt.legend(title="Config (Method/Backbone)", bbox_to_anchor=(1.01, 1), loc='upper left')
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # Thêm số liệu lên đầu mỗi cột
    for p in ax.patches:
        if p.get_height() > 0:
            ax.annotate(f"{p.get_height():.1f}",
                        (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='center',
                        xytext=(0, 5),
                        textcoords='offset points',
                        fontsize=8)  # Giảm font size một chút vì có nhiều cột

    plt.tight_layout()
    plt.show()
