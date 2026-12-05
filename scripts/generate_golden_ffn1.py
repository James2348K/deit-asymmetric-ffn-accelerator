# %%
import os
import timm
import numpy as np
import torch
import torch.nn as nn

# 🔒 【關鍵】：固定隨機種子，確保每次執行產出的數字 100% 相同、不浮動！
torch.manual_seed(42)
np.random.seed(42)

# 1. 自動定位路徑至 D:\DeiT_Pruning_Project\golden_data
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
golden_dir = os.path.join(project_root, "golden_data")
os.makedirs(golden_dir, exist_ok=True)

print("=" * 60)
print("  DeiT-Small Block 11 FFN1 Golden Data 產生器")
print("=" * 60)

# 2. 載入預訓練 DeiT-Small 模型
print("[1/4] 正在載入 DeiT-Small 預訓練模型...")
model = timm.create_model("deit_small_patch16_224", pretrained=True)
model.eval()

# 依照論文將 Block 11 的激勵函數換成 ReLU
target_block = model.blocks[11]
target_block.mlp.act = nn.ReLU()

# 3. 透過 Hook 攔截 FFN1 的輸入特徵向量 (384 維度)
captured_input = {}


def hook_input_fn(module, input, output):
  captured_input["ffn1_in"] = input[0].detach()


hook_handle = target_block.mlp.fc1.register_forward_hook(hook_input_fn)

# 丟入一張假圖像進行一次前向推論
print("[2/4] 執行前向傳播 (Forward Pass) 萃取輸入特徵...")
dummy_img = torch.randn(1, 3, 224, 224)
with torch.no_grad():
  _ = model(dummy_img)

hook_handle.remove()
# %%
# 取出 Token 0 的 384 維度特徵 (Shape: [384])
raw_token = captured_input["ffn1_in"][0, 0, :].numpy()

# 取出 FFN1 Neuron 0 的 384 個權重 (Shape: [384])
raw_weight_n0 = target_block.mlp.fc1.weight.data[0, :].numpy()

# 4. INT8 量化 (對稱量化至 -128 ~ 127)
print("[3/4] 執行 INT8 量化轉換...")


def quantize_to_int8(arr):
  max_val = np.max(np.abs(arr))
  scale = 127.0 / max_val if max_val > 0 else 1.0
  q_arr = np.clip(np.round(arr * scale), -128, 127).astype(np.int8)
  return q_arr, scale


token_int8, scale_token = quantize_to_int8(raw_token)
weight_int8, scale_w0 = quantize_to_int8(raw_weight_n0)


# 5. 輸出符合 Verilog $readmemh 的 Hex 檔案 (每行 64 個 INT8，低索引放 LSB)
def export_512bit_hex(int8_array, filepath):
  """將 384 維度以 64 個一組 (512-bit) 輸出成 6 行 hex"""
  with open(filepath, "w") as f:
    for i in range(0, len(int8_array), 64):
      chunk = int8_array[i : i + 64]
      # reversed 確保 chunk[0] 在右側 LSB，chunk[63] 在左側 MSB
      hex_str = "".join(f"{int(b) & 0xFF:02x}" for b in reversed(chunk))
      f.write(hex_str + "\n")


token_hex_path = os.path.join(golden_dir, "ffn1_input_token.hex")
weight_hex_path = os.path.join(golden_dir, "ffn1_weight_n0.hex")

export_512bit_hex(token_int8, token_hex_path)
export_512bit_hex(weight_int8, weight_hex_path)

# 6. 計算硬體對照的 Golden 數值 (INT32 累加和與 ReLU 輸出)
print("[4/4] 計算軟硬體比對 Golden 真值...")
# 384 維度純整數內積
acc_int32 = int(
    np.sum(token_int8.astype(np.int32) * weight_int8.astype(np.int32))
)

# 硬體算術右移 4 位元 (SHIFT_BITS = 4)
SHIFT_BITS = 4
scaled_val = acc_int32 >> SHIFT_BITS

# ReLU 與飽和截斷 (Clamp to 0 ~ 127)
if scaled_val <= 0:
  relu_out = 0
elif scaled_val > 127:
  relu_out = 127
else:
  relu_out = scaled_val

print("=" * 60)
print(f"✅ 輸入特徵已導出: {token_hex_path}")
print(f"✅ 權重檔案已導出: {weight_hex_path}")
print("-" * 60)
print(f"【Golden 1】FFN1 384 維度點積累加總和 (INT32) : {acc_int32}")
print(f"【Golden 2】算術右移 {SHIFT_BITS} 位元數值            : {scaled_val}")
print(f"【Golden 3】通過 ReLU 截斷最終輸出 (INT8)       : {relu_out}")
print("=" * 60)
# %%
