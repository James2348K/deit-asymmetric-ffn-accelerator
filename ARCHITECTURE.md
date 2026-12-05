# DeiT 稀疏加速硬體架構規範 (ARCHITECTURE.md)
## End-to-End HW/SW Co-Design Verification (Milestone: `v5.0-finetuned-topk-pass`)

### 一鍵重跑驗證指令 (Golden Data 匯出 + RTL Bit-Exact 模擬)
若未來修改 RTL 或重新調整剪枝門檻，直接在專案根目錄執行以下單行指令即可重新生成 Top-K 測資並完成 384 通道全自動比對：
```bash
cd /d d:\DeiT_Pruning_Project && python -u scripts/extract_block11_finetuned.py && iverilog -g2012 -y rtl -Y .sv -I rtl -o sim/tb_deit_ffn_block_cat_eval.vvp tb/tb_deit_ffn_block_cat_eval.sv && vvp sim/tb_deit_ffn_block_cat_eval.vvp


## 🌲 RTL 模組階層與隸屬關係 (Module Hierarchy)

```text
deit_ffn_block_top.sv (完整前饋網路加速器頂層)
│
├── 📦 Part A: FFN1 升維運算與活化 (Expansion & Activation)
│   ├── └── ffn1_compute_engine.sv (384 維度輸入 -> 1536 隱藏層矩陣乘法)
│   │   └── └── pe_unit.sv          (復用 INT8 乘加運算單元 MAC)
│   └── └── relu_activation.sv      (INT32 縮放/量化截斷 + ReLU 活化單元)
│
├── 📦 Dataflow Bridge: 串轉並打包暫存器 (Serial-to-Parallel Buffer)
│   └── └── sipo_4to1.sv            (收集 4 顆神經元純量，並列打包發射給 Stage 1)
│
└── 📦 Part B: 稀疏剪枝與 FFN2 壓縮 (Pruning & Sparse Compression)
    │   (頂層封裝: deit_pruning_accelerator_top.sv)
    │
    ├── 📦 Stage 1: ffn2_pruning_top.sv        (Figure 4.9: 剪枝決策子系統)
    │   ├── └── adder_tree_4in.sv     (4-to-1 INT8 空間加總樹)
    │   ├── └── accumulator.sv        (48 拍時間維度累加器)
    │   ├── └── pruning_evaluator.sv  (48 拍滿額計數器 + 門檻比較判定)
    │   └── └── index_buffer.sv       (合格神經元索引暫存與 8 筆批次打包 FIFO)
    │
    ├── 📦 Stage 2: sparse_weight_subsystem.sv (稀疏權重讀取子系統)
    │   ├── └── sparse_weight_fetcher.sv (狀態機：接收 index，產生 6 拍連續讀取位址)
    │   └── └── weight_sram.sv            (512-bit 寬度同步 SRAM 模型，1 拍讀取延遲)
    │
    └── 📦 Stage 3: ffn2_compute_engine.sv     (稀疏矩陣運算核心)
        ├── └── pe_array.sv               (64 路 SIMD 並行 MAC 陣列)
        │   └── └── pe_unit.sv            (單一 INT8 乘加運算單元 MAC)
        └── └── temp_sram_accumulator.sv  (論文 Fig 4.7：2048-bit 跨神經元暫存累積器)


```

---

## 模組管線與維度規格劃分

### Part A: FFN1 升維運算與活化 (Expansion & Activation)
1. **FFN1 矩陣乘法 (`ffn1_compute_engine.sv`)**：
   * **輸入維度**：Token 特徵向量 384 維度 (INT8)。
   * **運算維度**：乘上 FFN1 權重矩陣 ($384 \times 1536$)，擴展至 1536 維度之隱藏層。
   * **輸出格式**：每 6 拍（64×6=384）完成單一神經元內積累加，依序吐出 1536 顆神經元之 INT32 特徵流。
2. **ReLU 活化單元 (`relu_activation.sv`)**：
   * **數值縮放與截斷**：將 32-bit 累加和進行算術右移縮放 (Scale) 並飽和截斷 (Clamp) 至 8-bit (0 ~ 127)。
   * **ReLU 激活**：小於 0 之負數截斷為 0，產生高稀疏度特徵流並輸出至 Stage 1 進行評估。
3. **串轉並打包暫存器 (`sipo_4to1.sv`)**：
   * **資料流轉化**：解決 Part A「每 6 拍吐 1 顆神經元」與 Part B「每拍需 4 路並列輸入」的維度斷層。
   * **打包機制**：內部維護 2-bit 計數器與 3 筆暫存 Buffer，湊滿 4 顆後產生 1 拍 `out_valid` 脈衝，將 `{data0, data1, data2, data3}` 並行打入 Stage 1 加法樹。
   
### Part B: 稀疏剪枝與 FFN2 壓縮 (Pruning & Sparse Compression - 已完成)
1. **Stage 1 (Pruning Filter - Figure 4.9)**：
   * 4 路 INT8 並行加法樹累加 48 拍判定能量（累加單一神經元跨 192 個 Token 元素之激活值）。
   * 總能量未達門檻者自動淘汰捨棄（不啟動後端運算）。
   * 合格者將神經元編號 (0 ~ 1535) 寫入 `index_buffer` (FIFO)。
2. **Stage 2 (Sparse Weight Fetcher & SRAM)**：
   * 讀取合格神經元編號，產生對應 Weight SRAM 的連續存取位址（連續 6 拍）。
   * 同步搬移 6 拍 512-bit (64 個 INT8) 權重，具備 1 拍時序對齊暫存器。
3. **Stage 3 (Compute Engine & Temp SRAM Accumulator - Figure 4.7)**：
   * **PE Array**：64 顆 PE 執行單拍乘法向量運算（不跨拍累加）。
   * **管線對齊**：內建 1 拍延遲暫存器 (`pipe_page_addr_q`, `pipe_valid_q`)，消除 PE DFF 造成的寫入時序偏差。
   * **Temp SRAM**：深度 6、寬度 2048-bit ($64 \times 32\text{-bit}$)，首顆神經元覆寫載入，後續神經元跨拍累加 (Read-Modify-Write)，最終還原出 384 個輸出維度。
---
## ⚖️ 硬體原型與論文原著架構對照說明 (HW Architecture vs. Original Paper)

| 模組 / 機制 | 參考基準文獻 (Hsiung & Chang, 2026 [1])| 本專案實作原型 (Current Prototype) | 說明與設計考量 |
| :--- | :--- | :--- | :--- |
| **動態剪枝評估 (Stage 1)** | 累加全圖 192 個 Token 之能量進行門檻比較 | **完全一致 (4-in 加法樹 $\times$ 48 拍 = 192 Tokens)** | 100% 遵照論文演算法，評估神經元在全圖之總能量。 |
| **保留特徵儲存 (Feature Latch)** | 晶片內 Temp SRAM 同步暫存 192 個 Token 之活化純量 | **鎖存 Token 0 (Class Token) 特徵純量** | 避免初期雙緩衝 SRAM 定址過度複雜，聚焦驗證核心閉環。 |
| **FFN2 矩陣乘加 (Stage 3)** | 依序輪播累加 192 個 Token 之輸出向量 | **專注於 Class Token (Token 0) 之 FFN2 累加** | Vision Transformer 分類決策核心為 Class Token，此設計精簡控制狀態機，且預留平行擴充能力。 |


## 📚 參考基準文獻 (Reference Baseline)
[1] C.-L. Hsiung and T.-S. Chang, “Low-Power Vision Transformer Accelerator With Hardware-Aware Pruning and Optimized Dataflow,” IEEE Trans. Circuits Syst. I, vol. 73, no. 1, pp. 360–369, Jan. 2026, doi: 10.1109/TCSI.2025.3585054.


---

## Stage 2: sparse_weight_fetcher 規格

### 模組功能
將合格神經元索引 (0 ~ 1535) 轉換為 6 拍連續讀取的 Weight SRAM Word 位址。

### 維度與資料流
* **特徵長度**：384
* **單拍 SRAM 存取量**：64 values (512 bits)
* **讀取週期**：6 cycles

### 位址映射公式
* `Base Address [13:0]` = `latched_index * 6` = `({3'b0, latched_index} << 2) + ({3'b0, latched_index} << 1)`
* `SRAM Word Address [13:0]` = `Base Address + count` (`count = 0 ~ 5`)
  *(註：`latched_index` 為在 `needed_valid && fetcher_ready` 握手拍鎖存之內部暫存器)*

### 介面握手協議

#### 上游 (Stage 1 / Index Buffer)
* `needed_index [10:0]`：合格神經元索引
* `needed_valid`：上游資料有效旗標
* `fetcher_ready`：本模組空閒旗標（處於 count 0 ~ 5 讀取期間保持 LOW）

#### 下游 (Stage 3 / Compute Engine)
* `weight_sram_addr [13:0]`：SRAM 讀取位址
* `weight_valid`：權重讀取位址有效旗標
* `dim_done`：單一神經元 6 拍讀取完成旗標（對齊 SRAM 1 拍讀取延遲，於 count == 5 之下一拍拉高）

---

## Stage 3: ffn2_compute_engine 與 temp_sram 規格

### 模組功能
接收 Stage 2 搬出的 512-bit 稀疏權重與特徵純量，並行計算 64 路 INT8 乘法，並由內部 Temp SRAM 完成跨神經元的 384 維度累積。

### 內部子模組
1. **`pe_array.sv` (64-PE SIMD)**：
   * 每個 PE 負責 1 路 INT8 $\times$ INT8 乘法。
   * 控制訊號 `clr` 恆為 1，每拍直接載入當拍乘積，不跨拍內部累加。
2. **`temp_sram_accumulator.sv` (Temp SRAM 累積器)**：
   * **規格**：深度 6 (Page 0 ~ 5)，寬度 2048-bit ($64 \times 32\text{-bit}$)。
   * **首顆神經元 (`is_first_neuron = 1`)**：直接覆寫載入 6 拍初值。
   * **後續神經元 (`is_first_neuron = 0`)**：將當拍數值與 SRAM 舊值相加寫回。

### 管線延遲與控制線對齊 (Pipeline Latency Alignment)
* **PE Latency**：PE 內部乘法暫存器具備 1 拍延遲（$T_{\text{PE}} = 1 \text{ cycle}$）。
* **對齊機制**：內部將 `weight_valid`、分頁計數器 `cycle_cnt_q` 與 `dim_done` 皆通過 1 拍 DFF 推遲（`pipe_valid_q`, `pipe_page_addr_q`, `pipe_dim_done_q`），確保資料與位址在同一時脈正緣抵達 Temp SRAM 門口。
* **完成信號**：`dim_compute_done` 採時脈正緣暫存輸出，確保 Page 5 完整寫入 SRAM 後才通知外部系統。