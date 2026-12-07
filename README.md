# DeiT-Small Asymmetric Decoupled FFN Hardware Accelerator

針對 Vision Transformer (**DeiT-Small**) 設計之動態稀疏剪枝與非對稱解耦前饋網路（FFN）硬體加速器（SystemVerilog RTL）。

## 架構亮點與驗證成果
- **解耦異質雙階引擎**：將密集運算的 **FFN1（64-PE 向量內積引擎）** 與動態稀疏的 **FFN2（8-PE 外積廣播引擎）** 解耦，搭配雙緩衝 **Ping-Pong SRAM** 與 **Temp SRAM** 跨神經元累積器。
- **軟硬體協同設計**：將 DeiT-Small 全數 12 個 Block 之 GELU 漸進替換為 ReLU 並於 CIFAR-100 微調，達到 **85.53% Top-1 驗證準確率**，動態剪枝跳過率達 **33.53%**。
- **RTL 與 FPGA 評估**：於 Xilinx Artix-7 (`xc7a200t`) 完成合成與 Design Space Exploration（`64:64` 至 `64:2`），在 `64:8` 非對稱配置下達到 **106.36 MHz** 運作頻率與僅 **3.07%** 的管線延遲開銷。

## 專案目錄說明
- `rtl/`：核心 SystemVerilog 硬體模組（含頂層 `deit_ffn_block_top.sv`、FFN1/FFN2 運算引擎、動態剪枝評估器、稀疏權重讀取子系統、Ping-Pong Buffer 與 Temp SRAM 累積器）。
- `tb/`：各子模組與頂層 Bit-Exact 驗證之 SystemVerilog Testbenches。
- `golden_data/`：由微調後 DeiT-Small 模型匯出之 INT8 量化特徵、權重與黃金比對測資（`.hex` / `.txt`）。
- `scripts/`：模型特徵與權重匯出、黃金測資生成、DSE 設計空間探索與 Vivado PPA 自動化腳本。
- `scripts/01_deit_relu_finetune_export.ipynb`：Google Colab 執行環境之模型微調腳本，負責將 DeiT-Small 逐層由 GELU 替換為 ReLU 並於 CIFAR-100 微調至 85.53% Top-1 準確率，以及導出 INT8 二補數 HEX 黃金向量工具。
- `proposal/`：Design Space Exploration（DSE）基準數據、Pareto 曲線圖與 Vivado 合成報告（Timing / Utilization / Power）。
- `tools/`：RTL 檔案整理輔助腳本。
- `ARCHITECTURE.md`：完整模組階層、資料流管線與硬體微架構規格說明。

## 快速模擬驗證
請參閱 [`ARCHITECTURE.md`](./ARCHITECTURE.md) 內的 Icarus Verilog (`iverilog` / `vvp`) 編譯與模擬指令。