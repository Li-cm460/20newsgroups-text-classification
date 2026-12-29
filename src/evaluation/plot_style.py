"""统一所有实验图的中文字体、配色、刻度和图像输出。"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

FIGURES = Path(__file__).resolve().parents[2] / "results" / "figures"
BLUE, ORANGE, TEAL = "#2166A1", "#C35218", "#007B70"
INK, GRAY, LIGHT = "#162536", "#536371", "#ADC0D0"
SCALE = LinearSegmentedColormap.from_list(
    "frequency", ["#F6FAFD", "#C3DFF0", "#73B3D8", "#2876AC", "#083E70"])


# 功能：按系统可用字体选择中文字体，统一图中文字、轴线和刻度的视觉层次。
# 作用：让 Windows 和安装了中文字体的 Linux、macOS 能复现相同的图形。
# 输入：无需传参，使用 Matplotlib 在本机找到的字体列表。
# 输出：更新绘图默认设置，返回 None。
def configure():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    preferred = ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                 "Noto Sans CJK JP", "PingFang SC", "SimHei", "Arial Unicode MS"]
    chinese = next((name for name in preferred if name in fonts), None)
    if not chinese:
        raise RuntimeError("绘图需要中文字体，请先安装微软雅黑或 Noto Sans CJK SC。")
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [chinese, "DejaVu Sans"],
        "font.size": 11, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.85,
        "axes.unicode_minus": False, "axes.titlelocation": "center", "axes.titlepad": 9,
        "axes.labelsize": 11.5, "axes.labelpad": 6, "axes.titlesize": 12,
        "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "xtick.direction": "out", "ytick.direction": "out", "legend.fontsize": 10,
        "legend.frameon": False, "lines.linewidth": 1.8, "lines.markersize": 5,
        "figure.facecolor": "white", "savefig.facecolor": "white", "axes.grid": False,
    })


configure()


# 功能：为输出图添加居中的中文标题，保存后关闭画布。
# 作用：保留固定纵横比，让同一幅图用于 README 和打印报告时不会变形。
# 输入：fig 为画布，title 为总标题，path 为完整 PNG 路径，top 控制标题高度。
# 输出：输出 300 dpi PNG 文件，返回 None。
def save(fig, title, path, top=0.975):
    fig.suptitle(title, x=0.5, y=top, ha="center", va="top", fontsize=14, weight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


# 功能：按真实类别归一化混淆矩阵，单元格中保留原始篇数。
# 作用：同一行的颜色可比较各预测去向，统一色阶方便跨模型对照。
# 输入：matrix 为 (20, 20) 的整数矩阵，names 按编号排列，title 为图名，path 为输出路径。
# 输出：保存一张混淆矩阵图，返回 None。空格表示零篇。
def confusion(matrix, names, title, path):
    totals = matrix.sum(axis=1, keepdims=True)
    rates = matrix / np.maximum(totals, 1)
    fig, ax = plt.subplots(figsize=(12.1, 11))
    fig.subplots_adjust(left=0.245, right=0.884, bottom=0.225, top=0.928)
    image = ax.imshow(rates, vmin=0, vmax=1, cmap=SCALE, interpolation="none")
    ticks = np.arange(len(names))
    labels = list(names)  # 使用官方类别原名，与混淆矩阵表和逐篇预测一致。
    ax.set_xticks(ticks, labels, rotation=51, ha="right", rotation_mode="anchor", fontsize=9)
    ax.set_yticks(ticks, labels, fontsize=9.3)
    ax.set(xlabel="预测类别", ylabel="真实类别")
    ax.tick_params(length=3, pad=4)
    for i, j in zip(*matrix.nonzero()):
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=9,
                color="white" if rates[i, j] >= 0.64 else INK)
    bar = fig.colorbar(image, cax=fig.add_axes([0.901, 0.275, 0.013, 0.60]),
                       format=PercentFormatter(1, decimals=0))
    bar.set_label("占该真实类别的比例")
    save(fig, title + "（格内为篇数）", path)
