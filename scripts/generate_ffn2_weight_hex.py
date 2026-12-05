# %% [Cell 1: 匯入套件與環境設定]
import os
import torch
import timm
import numpy as np

# 自動找到此腳本所在目錄的上一層（即專案根目錄），換任何電腦都不會失效
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if '__file__' in globals() else os.path.abspath("..")
GOLDEN_DATA_DIR = os.path.join(PROJECT_ROOT, "golden_data")

os.makedirs(GOLDEN_DATA_DIR, exist_ok=True)
hex_path = os.path.join(GOLDEN_DATA_DIR, "weight_sram.hex")

TOTAL_DEPTH = 9216
WORDS_PER_NEURON = 6  # 384 / 64
NUM_PE = 64

# %% [Cell 2: 載入模型與權重萃取]
# 模型較大，放在獨立 Cell 避免每次除錯重複下載/載入
print("[Step 1] Loading DeiT-Small model from timm...")
model = timm.create_model("deit_small_patch16_224", pretrained=True)
model.eval()

# 抓取 Block 11 的 FFN2 權重 [384, 1536]
fc2_weight = model.blocks[11].mlp.fc2.weight.data
print("Weight shape:", fc2_weight.shape)

# %% [Cell 3: 量化與 Hex 打包]
sram_mem = ["0" * 128 for _ in range(TOTAL_DEPTH)]
TARGET_NEURONS = [5, 8]
neuron_int8_dict = {}

for n_idx in TARGET_NEURONS:
    weight_fp32 = fc2_weight[:, n_idx].numpy()
    max_val = np.max(np.abs(weight_fp32))
    scale = max_val / 127.0
    weight_int8 = np.clip(np.round(weight_fp32 / scale), -128, 127).astype(np.int8)
    neuron_int8_dict[n_idx] = weight_int8

    base_addr = n_idx * WORDS_PER_NEURON
    for cycle in range(WORDS_PER_NEURON):
        start_idx = cycle * NUM_PE
        end_idx = start_idx + NUM_PE
        chunk_64 = weight_int8[start_idx:end_idx]
        
        # PE[63] 在 MSB，PE[0] 在 LSB
        hex_word = "".join(f"{(int(val) & 0xFF):02x}" for val in reversed(chunk_64))
        sram_mem[base_addr + cycle] = hex_word

# 寫入 .hex
with open(hex_path, "w") as f:
    for line in sram_mem:
        f.write(line + "\n")
print(f"Written to '{hex_path}'")

# %% [Cell 4: 計算 Golden 驗證參考值]
ACT_N5 = 48
ACT_N8 = 24

w5 = neuron_int8_dict[5]
w8 = neuron_int8_dict[8]

n5_pe0  = int(w5[0])  * ACT_N5
n5_pe63 = int(w5[63]) * ACT_N5

n8_pe0  = int(w8[0])  * ACT_N8
n8_pe63 = int(w8[63]) * ACT_N8

accum_pe0  = n5_pe0 + n8_pe0
accum_pe63 = n5_pe63 + n8_pe63

print(f"Expected Dump PE[0]  = {n5_pe0} + ({n8_pe0}) = {accum_pe0}")
print(f"Expected Dump PE[63] = {n5_pe63} + ({n8_pe63}) = {accum_pe63}")
# %%
