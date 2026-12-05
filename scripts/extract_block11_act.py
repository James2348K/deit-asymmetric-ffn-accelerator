# %% [1] 環境與路徑設定
import os
import urllib.request
import torch
import timm
from PIL import Image
from torchvision import transforms
import torch.nn as nn
import numpy as np

# 兼顧一般命令列執行與 VS Code Interactive (Shift+Enter) 的專案路徑判斷
if "__file__" in locals():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
else:
    project_root = os.getcwd()

output_dir = os.path.join(project_root, "golden_data")
os.makedirs(output_dir, exist_ok=True)

image_path = os.path.join(project_root, "tabby_cat.jpg")
hex_output_path = os.path.join(output_dir, "act_block11.hex")

print(f"[*] 專案根目錄: {project_root}")
print(f"[*] Hex 輸出目標: {hex_output_path}")

# %% [2] 下載 ImageNet Class 281 (Tabby Cat) 測試圖片
if not os.path.exists(image_path):
    print(f"[*] 正在下載 ImageNet Class 281 (Tabby Cat) 測試圖片至: {image_path} ...")
    cat_url = "https://upload.wikimedia.org/wikipedia/commons/4/4d/Cat_November_2010-1a.jpg"
    try:
        req = urllib.request.Request(
            cat_url, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req) as response, open(image_path, 'wb') as out_file:
            out_file.write(response.read())
        print("[+] 圖片下載成功！")
    except Exception as e:
        print(f"[!] 下載失敗: {e}，改用隨機灰階影像作為防呆測資。")
        dummy_img = Image.new('RGB', (224, 224), color=(128, 128, 128))
        dummy_img.save(image_path)
else:
    print(f"[+] 測試圖片已就緒: {image_path}")

# %% [3] 載入 DeiT-Small 預訓練模型
print("[*] 正在載入 DeiT-Small 預訓練模型 (deit_small_patch16_224)...")
model = timm.create_model('deit_small_patch16_224', pretrained=True)
model.eval()
print("[+] 模型權重載入完畢！")

# 將全模型 12 個 Block 的 MLP 活化函數從 GELU 替換為 ReLU


for block in model.blocks:
    block.mlp.act = nn.ReLU()

print("[+] 已將全模型 12 層 Block 的活化函數成功替換為 ReLU！")

# %% [4] 影像前處理與 Forward Hook 攔截 Block 11 輸入特徵
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

raw_img = Image.open(image_path).convert('RGB')
input_tensor = preprocess(raw_img).unsqueeze(0)  # Shape: [1, 3, 224, 224]

# 註冊 Forward Hook 截錄 Block 11 FFN 輸入活化特徵 (即 norm2 輸出)
block11_act = {}
def hook_fn(module, input, output):
    block11_act['act'] = input[0].detach()

hook_handle = model.blocks[11].mlp.register_forward_hook(hook_fn)

print("[*] 執行模型前向傳播推論 (Forward Pass)...")
with torch.no_grad():
    logits = model(input_tensor)
    pred_class = logits.argmax(dim=-1).item()
    confidence = torch.softmax(logits, dim=-1)[0, pred_class].item() * 100.0

hook_handle.remove()
print(f"[+] 推論完成！預測類別 ID: {pred_class} (Class 281 = Tabby Cat), 信心度: {confidence:.2f}%")

# %% [5] 提取 192 Tokens 並進行 INT8 對稱量化
# 提取 192 個 Patch Token (包含 Class Token，共 192 筆)，維度 [192, 384]
raw_tokens = block11_act['act'][0, :192, :]

max_val = raw_tokens.abs().max()
scale = 127.0 / max_val if max_val > 0 else 1.0
act_int8 = torch.clamp(torch.round(raw_tokens * scale), -128, 127).to(torch.int8)

print(f"[*] 特徵張量維度: {act_int8.shape}")
print(f"[*] 量化範圍檢視: min = {act_int8.min().item()}, max = {act_int8.max().item()}")

# %% [6] 導出為 Verilog Hex 格式 ($readmemh)
print(f"[*] 正在寫入 Hex 檔案至: {hex_output_path} ...")
total_elements = 0
with open(hex_output_path, "w") as f:
    for t_idx in range(192):
        for ch_idx in range(384):
            val = int(act_int8[t_idx, ch_idx].item())
            # 8-bit 二補數轉換
            f.write(f"{(val & 0xFF):02X}\n")
            total_elements += 1

print(f"[+] 導出成功！總共寫入 {total_elements} 筆 INT8 特徵資料 (192 x 384)。")
print(f"[+] 檔案位置: {hex_output_path}")

# %% [7] 軟體端 Golden Reference 計算與導出 (FFN1 -> ReLU -> Pruning -> FFN2 Token 0 稀疏累加)


print("\n" + "=" * 70)
print("   [Cell 7] 計算 Block 11 真實 Golden Reference (對齊硬體 RTL 規格)")
print("=" * 70)

# -------------------------------------------------------------
# 1. 硬體架構參數 (嚴格對齊 deit_ffn_block_top.sv)
# -------------------------------------------------------------
SHIFT_BITS = 4            # ReLU 縮放右移位元數 (SHIFT_BITS = 4)
PRUNE_THRESHOLD = 500     # 能量剪枝門檻值 (192 Tokens 總能量累積)
HIDDEN_DIM = 384          # 隱藏層維度 (也是 FFN2 輸出維度)
FFN1_EXPAND_DIM = 1536    # FFN1 升維神經元數量

# -------------------------------------------------------------
# 2. 提取 Block 11 權重並進行 INT8 對稱量化 (-128 ~ 127)
# -------------------------------------------------------------
fc1_weight = model.blocks[11].mlp.fc1.weight.detach()  # Shape: [1536, 384]
fc2_weight = model.blocks[11].mlp.fc2.weight.detach()  # Shape: [384, 1536]

scale_w1 = 127.0 / fc1_weight.abs().max().item()
w1_int8 = torch.clamp(torch.round(fc1_weight * scale_w1), -128, 127).to(torch.int32).numpy()

scale_w2 = 127.0 / fc2_weight.abs().max().item()
w2_int8 = torch.clamp(torch.round(fc2_weight * scale_w2), -128, 127).to(torch.int32).numpy()

# 轉為 NumPy 進行純整數矩陣運算 (act_np: [192, 384])
act_np = act_int8.to(torch.int32).numpy()

# -------------------------------------------------------------
# 3. 模擬 FFN1 Dense Engine + ReLU 活化
# -------------------------------------------------------------
# 矩陣乘法: [192, 384] @ [384, 1536] -> [192, 1536]
dot_product = np.matmul(act_np, w1_int8.T)
shifted_val = dot_product >> SHIFT_BITS
relu_out = np.clip(shifted_val, 0, 127).astype(np.int8)  # [192, 1536]

# -------------------------------------------------------------
# 4. 模擬 Energy Pruning Unit (評估 1536 顆神經元之 192 Tokens 全域能量)
# -------------------------------------------------------------
total_energy_per_neuron = np.sum(relu_out.astype(np.int32), axis=0)  # Shape: [1536]
qualified_mask = total_energy_per_neuron > PRUNE_THRESHOLD
qualified_neuron_indices = np.where(qualified_mask)[0]

total_qualified = len(qualified_neuron_indices)
pruning_ratio = (1.0 - total_qualified / FFN1_EXPAND_DIM) * 100.0

print(f"[*] FFN1 總神經元數: {FFN1_EXPAND_DIM}")
print(f"[*] 通過門檻 (能量 > {PRUNE_THRESHOLD}) 之神經元數: {total_qualified} 顆")
print(f"[*] 剪枝跳過率 (Pruning / Skip Ratio): {pruning_ratio:.2f}%")

# -------------------------------------------------------------
# 5. 模擬 FFN2 Sparse Engine (專屬鎖存 Token 0 / Class Token 進行累加)
# -------------------------------------------------------------
accum_sram = np.zeros(HIDDEN_DIM, dtype=np.int32)
token0_relu = relu_out[0].astype(np.int32)  # 鎖存 Token 0 (Class Token)

for n_idx in qualified_neuron_indices:
    act_val = token0_relu[n_idx]
    w2_col = w2_int8[:, n_idx]  # 取出第 n_idx 顆合格神經元對應的 384 個輸出權重
    accum_sram += act_val * w2_col

print(f"[+] Token 0 累積完成！SRAM[0] = {accum_sram[0]}, SRAM[63] = {accum_sram[63]}")

# -------------------------------------------------------------
# 6. 導出 Golden 答案至 golden_data 資料夾
# -------------------------------------------------------------
golden_sram_hex_path = os.path.join(output_dir, "golden_sram_b11.hex")
golden_neurons_txt_path = os.path.join(output_dir, "golden_qualified_neurons.txt")

# 輸出 384 個通道的 32-bit INT32 Hex (8-digit 二補數，供 dump_data / Temp SRAM 比對)
with open(golden_sram_hex_path, "w") as f:
    for val in accum_sram:
        f.write(f"{(int(val) & 0xFFFFFFFF):08X}\n")

# 輸出合格神經元座號清單 (供驗收硬體剪枝電路)
with open(golden_neurons_txt_path, "w") as f:
    for n_idx in qualified_neuron_indices:
        f.write(f"{n_idx}\n")

print(f"[+] Golden SRAM Hex 已儲存至: {golden_sram_hex_path}")
print(f"[+] 合格神經元清單已儲存至: {golden_neurons_txt_path}")
print("=" * 70)
# -------------------------------------------------------------
# 7. 導出硬體專用 512-bit 打包權重 Hex (對齊 64-PE x 6-cycle 匯流排)
# -------------------------------------------------------------
NUM_PE = 64
WORDS_PER_NEURON = 6  # 384 / 64 = 6

ffn1_w_hex_path = os.path.join(output_dir, "ffn1_weight_b11_cat.hex")
ffn2_w_hex_path = os.path.join(output_dir, "ffn2_weight_sram_b11_cat.hex")

# 導出 FFN1 權重 [1536, 384] -> 9216 行 (每行 512-bit, PE[63] 在 MSB, PE[0] 在 LSB)
with open(ffn1_w_hex_path, "w") as f:
    for n_idx in range(FFN1_EXPAND_DIM):
        w_row = w1_int8[n_idx]  # [384]
        for cyc in range(WORDS_PER_NEURON):
            chunk = w_row[cyc * NUM_PE : (cyc + 1) * NUM_PE]
            hex_word = "".join(f"{(int(val) & 0xFF):02X}" for val in reversed(chunk))
            f.write(hex_word + "\n")

# 導出 FFN2 權重 [384, 1536] -> 9216 行 (每行 512-bit, PE[63] 在 MSB, PE[0] 在 LSB)
with open(ffn2_w_hex_path, "w") as f:
    for n_idx in range(FFN1_EXPAND_DIM):
        w_col = w2_int8[:, n_idx]  # [384]
        for cyc in range(WORDS_PER_NEURON):
            chunk = w_col[cyc * NUM_PE : (cyc + 1) * NUM_PE]
            hex_word = "".join(f"{(int(val) & 0xFF):02X}" for val in reversed(chunk))
            f.write(hex_word + "\n")

print(f"[+] FFN1 權重 Hex 已儲存至: {ffn1_w_hex_path}")
print(f"[+] FFN2 SRAM 權重 Hex 已儲存至: {ffn2_w_hex_path}")
# %% 