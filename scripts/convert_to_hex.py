#%%
import os
import numpy as np

# 以目前腳本所在的目錄為基準，精確定位 golden_data 資料夾
script_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(script_dir)  # 回到 D:\DeiT_Model_Exploration

input_txt = os.path.join(base_dir, "golden_data", "ffn_post_activation_b11.txt")
output_hex = os.path.join(base_dir, "golden_data", "ffn_post_act_b11_int8.hex")

#%%
print(f"正在讀取: {input_txt}")
data = np.loadtxt(input_txt) # Shape: (197, 1536)

#%%
# 簡易對稱量化到 INT8 (0 ~ 127，因為經過 ReLU 沒有負數)
max_val = np.max(data)
scale = 127.0 / max_val if max_val > 0 else 1.0
quantized_data = np.round(data * scale).astype(np.uint8)

print(f"最大浮點數值: {max_val:.4f}, 量化 Scale: {scale:.4f}")
print(f"量化後非零元素個數: {np.count_nonzero(quantized_data)} / {quantized_data.size}")

#%%
# 輸出成 Verilog $readmemh 可以直接讀取的 hex 檔案
# 每一行代表 8 個元素 (對應硬體一次吃 8 個 element 的架構)
flattened = quantized_data.flatten()
with open(output_hex, "w") as f:
    for i in range(0, len(flattened), 8):
        chunk = flattened[i:i+8]
        # 轉成 2 位數 hex
        hex_str = "".join(f"{b:02x}" for b in reversed(chunk))
        f.write(hex_str + "\n")

print(f"成功產出硬體驗證專用 Hex 檔案: {output_hex}")
#%%
