import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_interactive(df: pd.DataFrame, target: str, method: str, backbone: str):
    """
    Vẽ biểu đồ cột (Grouped Bar Chart) kèm đường xu hướng để so sánh F1 của các class qua các mốc shot.
    """
    if df.empty:
        print("⚠️ Không có dữ liệu cho lựa chọn này.")
        return

    # Đảm bảo k_shot được coi là chuỗi phân loại (string) để không bị bỏ sót mốc
    df["k_shot"] = df["k_shot"].astype(str)

    # Sắp xếp lại thứ tự k_shot theo số lượng (10, 30, 50... thay vì 10, 100, 30)
    unique_shots = sorted(df["k_shot"].unique(), key=lambda x: int(x))
    df["k_shot"] = pd.Categorical(df["k_shot"], categories=unique_shots, ordered=True)
    df = df.sort_values(by=["k_shot", "class_name"])

    plt.figure(figsize=(15, 7))

    # Vẽ cột
    ax = sns.barplot(
        data=df,
        x="k_shot",
        y="f1",
        hue="class_name",
        palette="tab10",
        errorbar=None,  # Tắt error bar cho gọn (nếu muốn hiện std thì bỏ dòng này)
        edgecolor="black",
        linewidth=0.5
    )

    # Vẽ đường xu hướng đè lên cột để dễ nhìn
    sns.lineplot(
        data=df,
        x="k_shot",
        y="f1",
        hue="class_name",
        palette="tab10",
        marker="o",
        linewidth=2,
        legend=False,
        ax=ax
    )

    plt.title(f"F1 Score theo Shot - {target.upper()} | {method}/{backbone}", fontsize=16, fontweight='bold')
    plt.xlabel("Số lượng Shot (k)", fontsize=13)
    plt.ylabel("F1 Score (%)", fontsize=13)
    plt.ylim(0, 105)

    # Chỉnh legend ra ngoài
    plt.legend(title="Hành động", bbox_to_anchor=(1.01, 1), loc='upper left')

    # Lưới nền
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

