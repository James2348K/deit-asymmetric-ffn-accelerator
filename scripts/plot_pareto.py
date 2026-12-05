# D:\DeiT_Pruning_Project\scripts\plot_pareto.py
#!/usr/bin/env python3
# %% [Cell 0: 環境與說明]
"""
scripts/plot_pareto.py
合併 proposal/dse_benchmark_results.csv 與 vivado_ppa_results.csv，繪製 Post-Synthesis PPA 權衡圖
輸出出版級純向量圖檔至 proposal/pareto_curve.pdf (供 Overleaf / 推甄書審使用)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

# %% [Cell 1: 路徑錨定與資料載入]
if "__file__" in globals():
    SCRIPT_DIR = Path(__file__).resolve().parent
else:
    cwd = Path.cwd()
    SCRIPT_DIR = cwd if cwd.name == "scripts" else cwd / "scripts"

PROJECT_ROOT = SCRIPT_DIR.parent
PROPOSAL_DIR = PROJECT_ROOT / "proposal"

CSV_SIM = PROPOSAL_DIR / "dse_benchmark_results.csv"
CSV_PPA = PROPOSAL_DIR / "vivado_ppa_results.csv"
OUTPUT_PDF = PROPOSAL_DIR / "pareto_curve.pdf"

assert CSV_SIM.exists() and CSV_PPA.exists(), "[Error] 找不到模擬或 Vivado PPA CSV 檔案！"

# 載入 CSV 資料
df_sim = pd.read_csv(CSV_SIM)
df_ppa = pd.read_csv(CSV_PPA)
df = pd.merge(df_sim, df_ppa, on=["config", "ffn2_num_pe", "fetch_cycles"])
print("[Check] 載入 DSE 數據:")
print(df[["config", "ffn2_num_pe", "total_cycles", "status"]])

# %% [Cell 2: 真實推論延遲 (ms) 與單層能耗 (mJ) 計算]
# Latency (ms) = Cycles / (Fmax_MHz * 1e3)
df["latency_ms"] = df["total_cycles"] / (df["fmax_mhz"] * 1e3)
df["energy_mj"] = df["total_power_w"] * df["latency_ms"]  # W * ms = mJ

print("[Check] 合併後真實 PPA 數據:")
print(df[["config", "latency_ms", "lut", "ff", "total_power_w", "energy_mj"]])

# %% [Cell 3: 繪製學術級雙軸 Pareto 分析圖]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.linewidth"] = 1.2

fig, ax1 = plt.subplots(figsize=(8.5, 5.2))

x = range(len(df))
x_labels = [
    f"{cfg}\n(PE:{pe})"
    for cfg, pe in zip(df["config"], df["ffn2_num_pe"], strict=False)
]

# 左軸 (ax1): 實際推論延遲 (ms @ 106.36 MHz)
color_lat = "#1f77b4"  # 科技藍
ax1.set_xlabel("Hardware Configuration (FFN1:FFN2)", fontweight="bold", labelpad=10)
ax1.set_ylabel(
    "Actual Inference Latency (ms) @ 106.36 MHz",
    color=color_lat,
    fontweight="bold",
    labelpad=8,
)
line1 = ax1.plot(
    x,
    df["latency_ms"],
    marker="o",
    markersize=8,
    color=color_lat,
    linewidth=2.5,
    label="Actual Inference Latency (ms) @ 106.36 MHz",
)
ax1.tick_params(axis="y", labelcolor=color_lat)

# 動態設定 Y 軸範圍 (留出上下邊距避免文字重疊)
ax1.set_ylim(19.0, 23.8)
for i, val in enumerate(df["latency_ms"]):
    if i == 0:
        xytext = (24, 10)  # 往右推一點，避開左邊 y 軸
    elif i == 3:
        xytext = (0, -18)
    elif i == 4:
        xytext = (-16, 10)
    elif i == len(df) - 1:
        xytext = (-34, -3)
    else:
        xytext = (0, 10)
    ax1.annotate(
        f"{val:.2f} ms",
        (x[i], val),
        textcoords="offset points",
        xytext=xytext,
        ha="center",
        color=color_lat,
        fontweight="bold",
        fontsize=9.5,
    )

# 右軸 (ax2): Vivado 合成後面積 (Slice LUTs)
ax2 = ax1.twinx()
color_area = "#d62728"  # 警示紅
ax2.set_ylabel(
    "Post-Synthesis Area (Slice LUTs)", color=color_area, fontweight="bold", labelpad=8
)
line2 = ax2.plot(
    x,
    df["lut"],
    marker="s",
    markersize=8,
    linestyle="--",
    color=color_area,
    linewidth=2.5,
    label="Post-Synthesis Area (Slice LUTs)",
)
ax2.tick_params(axis="y", labelcolor=color_area)
ax2.set_ylim(5000, 7200)

for i, txt in enumerate(df["lut"]):
    if i == 2:
        xytext_lut = (0, 10)
    elif i == 3:
        xytext_lut = (30, 8)
    else:
        xytext_lut = (0, -18)
    ax2.annotate(
        f"{txt:,}",
        (x[i], txt),
        textcoords="offset points",
        xytext=xytext_lut,
        ha="center",
        color=color_area,
        fontweight="bold",
        fontsize=9.5,
    )

# X 軸設定
ax1.set_xticks(x)
ax1.set_xticklabels(x_labels, fontsize=9.5)
ax1.grid(True, linestyle=":", alpha=0.6)

# 圖例合併
lines = line1 + line2
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc="lower center", bbox_to_anchor=(0.45, 0.010), framealpha=0.95)

# 標題與標註最佳設計點 (Plan D: 64:8，FFN2 算力縮減 8 倍且延遲僅增加 3.07%)
plt.title(
    "Post-Synthesis FPGA PPA Trade-off: DeiT-Small Block 11 (xc7a200t)",
    fontweight="bold",
    pad=15,
)
lat_overhead_d = (
    (df["total_cycles"].iloc[3] - df["total_cycles"].iloc[0])
    / df["total_cycles"].iloc[0]
) * 100
ax1.annotate(
    f"Design Target: Plan D (64:8)\n8x FFN2 PE Reduction, +{lat_overhead_d:.2f}% Latency\n(FPGA MUX & control dominate LUTs across PEs)",
    xy=(3, df["latency_ms"].iloc[3]),
    xytext=(3.58, 22.85),
    arrowprops=dict(facecolor="#2ca02c", shrink=0.08, width=1.5, headwidth=8),
    ha="center",
    fontweight="bold",
    color="#2ca02c",
    fontsize=8.8,
    bbox=dict(boxstyle="round,pad=0.4", fc="#eafaf1", ec="#2ca02c", lw=1.2),
)

plt.tight_layout()

# %% [Cell 4: 輸出圖檔 (書審向量 PDF)]
plt.savefig(OUTPUT_PDF, bbox_inches="tight")
print(f"\n[Success] 書審專用向量圖已成功儲存至: {OUTPUT_PDF}")



# %% [Cell 5: 自動匯出零誤差 LaTeX 表格至論文專案]
LATEX_TABLE_PATH = Path(r"D:\Proposal_ViT_FFN_Accelerator\sections\table_dse_ppa.tex")

lines = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Post-Synthesis FPGA PPA and DSE Results on Xilinx Artix-7 (xc7a200t) at $F_{\max} = 106.36\text{ MHz}$}",
    r"\label{tab:dse_results}",
    r"\renewcommand{\arraystretch}{1.15}",
    r"\resizebox{\columnwidth}{!}{%",
    r"\begin{tabular}{lcccccc}",
    r"\hline",
    r"\textbf{Config (FFN1:2)} & \textbf{Cycles} & \textbf{Latency (ms)} & \textbf{LUTs} & \textbf{FFs} & \textbf{Power (W)} & \textbf{Energy (mJ)} \\",
    r"\hline",
]

for idx, row in df.iterrows():
    cfg = row["config"]
    cyc = f"{int(row['total_cycles']):,}"
    lat = f"{row['latency_ms']:.2f}"
    lut = f"{int(row['lut']):,}"
    ff  = f"{int(row['ff']):,}"
    pwr = f"{row['total_power_w']:.3f}"
    eng = f"{row['energy_mj']:.2f}"
    if idx == 3:  # 粗體強調最佳甜蜜點 Plan D (64:8)
        lines.append(
            rf"\textbf{{{cfg}}} & \textbf{{{cyc}}} & \textbf{{{lat}}} & \textbf{{{lut}}} & \textbf{{{ff}}} & \textbf{{{pwr}}} & \textbf{{{eng}}} \\"
        )
    else:
        lines.append(f"{cfg} & {cyc} & {lat} & {lut} & {ff} & {pwr} & {eng} \\\\")

lines.extend([
    r"\hline",
    r"\end{tabular}%",
    r"}",
    r"\end{table}",
])

LATEX_TABLE_PATH.write_text("\n".join(lines), encoding="utf-8")
print(f"[Success] 零誤差 LaTeX 表格已自動輸出至: {LATEX_TABLE_PATH}")