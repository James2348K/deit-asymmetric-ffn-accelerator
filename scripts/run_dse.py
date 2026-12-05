# D:\DeiT_Pruning_Project\scripts\run_dse.py
#!/usr/bin/env python3
# %% [Cell 0: 環境重設與說明 (僅在 Interactive 視窗互動時手動執行)]
# 如果在 VS Code Interactive 視窗測試，需要清空記憶體變數時可解除下一行註解執行：
# %reset -f

"""
scripts/run_dse.py
Design Space Exploration (DSE) 自動化腳本
支援 VS Code Interactive Mode (# %%) 逐步除錯
"""

import os
import re
import subprocess
import sys
import shutil
from pathlib import Path
import csv

# %% [Cell 1: 路徑錨定檢查]
# 無論是 Interactive 模式還是終端機執行，皆能正確取得專案根目錄
if "__file__" in globals():
    SCRIPT_DIR = Path(__file__).resolve().parent
else:
    # 支援在未存檔或直接反白執行時的備案
    # 如果當前目錄名稱已經是 "scripts"，就直接用當前目錄；否則再補上 / "scripts"
    cwd = Path.cwd()
    SCRIPT_DIR = cwd if cwd.name == "scripts" else cwd / "scripts"

PROJECT_ROOT = SCRIPT_DIR.parent
RTL_DIR = PROJECT_ROOT / "rtl"
TB_DIR = PROJECT_ROOT / "tb"
SIM_DIR = PROJECT_ROOT / "sim"
PROPOSAL_DIR = PROJECT_ROOT / "proposal"
CSV_FILE = PROPOSAL_DIR / "dse_benchmark_results.csv"

SIM_DIR.mkdir(parents=True, exist_ok=True)
PROPOSAL_DIR.mkdir(parents=True, exist_ok=True)

print(f"[Check] Project Root: {PROJECT_ROOT}")
print(f"[Check] RTL Dir     : {RTL_DIR.exists()}")
print(f"[Check] TB Dir      : {TB_DIR.exists()}")

# %% [Cell 2: 組態設定]
CONFIGS = [
    {
        "name": "Baseline (64:64)",
        "ffn2_num_pe": 64,
        "fetch_cycles": 6,
        "tag": "64pe",
    },
    {
        "name": "Plan B (64:32)",
        "ffn2_num_pe": 32,
        "fetch_cycles": 12,
        "tag": "32pe",
    },
    {
        "name": "Plan C (64:16)",
        "ffn2_num_pe": 16,
        "fetch_cycles": 24,
        "tag": "16pe",
    },
    {
        "name": "Plan D (64:8)",
        "ffn2_num_pe": 8,
        "fetch_cycles": 48,
        "tag": "8pe",
    },
    {
        "name": "Plan E (64:4)",
        "ffn2_num_pe": 4,
        "fetch_cycles": 96,
        "tag": "4pe",
    },
    {
        "name": "Plan F (64:2)",
        "ffn2_num_pe": 2,
        "fetch_cycles": 192,
        "tag": "2pe",
    },
]

# %% [Cell 3: 核心模擬函式定義]
def run_single_simulation(cfg):
    """編譯並執行單一組態，回傳抓取到的微調 Top-K 整層推論延遲數據"""
    print(f"\n[DSE Runner] =================== Running {cfg['name']} ===================")
    mdir_path = PROJECT_ROOT / f"obj_dir_{cfg['tag']}"
    exe_path = mdir_path / "Vtb_deit_ffn_block_cat_eval.exe"
    cat_tb_path = TB_DIR / "tb_deit_ffn_block_cat_eval.sv"
    rtl_files = [str(f) for f in sorted(RTL_DIR.glob("*.sv"))]

    # 確保 Windows Python 找得到 MSYS2 UCRT64 的 verilator、make 與 g++
    env = os.environ.copy()
    env["PATH"] = r"C:\msys64\ucrt64\bin;C:\msys64\usr\bin;" + env.get("PATH", "")
    env["VERILATOR_ROOT"] = "C:/msys64/ucrt64/share/verilator"

    # 清除舊編譯目錄，避免殘留快取
    if mdir_path.exists():
        shutil.rmtree(mdir_path)

    # 組合 Verilator 指令 (需呼叫 perl 執行 verilator 腳本)
    compile_cmd = [
        r"C:\msys64\ucrt64\bin\verilator_bin.exe",
        "--binary",
        "--timing",
        "-j", "0",
        "-Wno-fatal",
        "-CFLAGS", "-std=c++17",
        "-LDFLAGS", "-static-libstdc++ -static-libgcc",
        "--Mdir", str(mdir_path),
        "-I" + str(RTL_DIR),
        f"-GFFN2_NUM_PE={cfg['ffn2_num_pe']}",
        f"-GFFN2_FETCH_CYC={cfg['fetch_cycles']}",
        *rtl_files,
        str(cat_tb_path),
        "--top-module", "tb_deit_ffn_block_cat_eval",
    ]

    print(
        f"[Compile] Verilator (FFN2_NUM_PE={cfg['ffn2_num_pe']},"
        f" FFN2_FETCH_CYC={cfg['fetch_cycles']})..."
    )

    compile_proc = subprocess.run(compile_cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)

    if compile_proc.returncode != 0:
        print("[Error] Compilation failed:")
        print(compile_proc.stderr)
        return None

    # 執行編譯出來的獨立 .exe 模擬檔
    print(f"[Simulate] Running {exe_path.name} (1,536 neurons x 192 Top-K tokens)...")
    sim_proc = subprocess.run([str(exe_path)], cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
    stdout = sim_proc.stdout

    # 模擬完自動清理該組態的暫存編譯資料夾，保持專案乾淨
    if mdir_path.exists():
        shutil.rmtree(mdir_path)

    is_pass = "[PASS] REAL IMAGENET INFERENCE BIT-EXACT MATCH (384/384 Channels)!" in stdout

    # 解析 Terminal 中的關鍵數據 (Fine-tuned All-ReLU + Top-K)
    qual_match = re.search(r"Hardware Qualified Neurons\s*:\s*(\d+)", stdout)
    skip_match = re.search(r"Hardware Skip Ratio\s*:\s*([\d.]+)%", stdout)
    total_match = re.search(r"Total Simulation Cycles:\s*(\d+)", stdout)

    qualified_neurons = int(qual_match.group(1)) if qual_match else -1
    skip_ratio = float(skip_match.group(1)) if skip_match else -1.0
    total_cycles = int(total_match.group(1)) if total_match else -1

    print(f"[Result] Status: {'PASS' if is_pass else 'FAIL'}")
    print(f"[Result] Qualified: {qualified_neurons}/1536 | Skip: {skip_ratio:.2f}% | Total Cycles: {total_cycles}")

    return {
        "name": cfg["name"],
        "ffn2_num_pe": cfg["ffn2_num_pe"],
        "fetch_cycles": cfg["fetch_cycles"],
        "qualified_neurons": qualified_neurons,
        "skip_ratio": skip_ratio,
        "total_cycles": total_cycles,
        "status": "PASS" if is_pass else "FAIL",
    }

# %% [Cell 4: CSV 報表產出函式定義]
def update_csv_report(results):
    """將微調 Top-K 真實 DSE 結果寫入 proposal/dse_benchmark_results.csv"""
    fieldnames = [
        "config",
        "ffn2_num_pe",
        "fetch_cycles",
        "qualified_neurons",
        "skip_ratio_pct",
        "total_cycles",
        "status",
    ]
    with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "config": r["name"],
                "ffn2_num_pe": r["ffn2_num_pe"],
                "fetch_cycles": r["fetch_cycles"],
                "qualified_neurons": r["qualified_neurons"],
                "skip_ratio_pct": r["skip_ratio"],
                "total_cycles": r["total_cycles"],
                "status": r["status"],
            })
    print(f"\n[DSE Report] CSV 儲存成功: {CSV_FILE}")

# %% [Cell 5: 執行主迴圈 (測試時可單獨跑這個 Cell)]
if __name__ == "__main__":
    results = []
    for cfg in CONFIGS:
        res = run_single_simulation(cfg)
        if res:
            results.append(res)
    if results:
        update_csv_report(results)
# %%