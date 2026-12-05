# D:\DeiT_Pruning_Project\scripts\extract_block11_finetuned.py
# %% [1] 環境、控制開關與路徑設定
import os
import urllib.request
import torch
import timm
from PIL import Image
from torchvision import transforms
import torch.nn as nn
import numpy as np

# =============================================================
# [單一總開關] 切換無 Top-K (第一階段除錯) / 有 Top-K (第二階段真實評測)
# =============================================================
USE_TOPK = True  # 先跑 False 確認 100% Bit-Exact，過關後改 True 測真實稀疏度！

if "__file__" in locals():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
else:
    project_root = os.getcwd()

sub_folder = "relu_finetuned_topk" if USE_TOPK else "relu_finetuned_notopk"
output_dir = os.path.join(project_root, "golden_data", sub_folder)
os.makedirs(output_dir, exist_ok=True)

image_path = os.path.join(project_root, "tabby_cat.jpg")
ckpt_path = os.path.join(project_root, "model", "deit_small_all_relu_finetuned.pth")
hex_output_path = os.path.join(output_dir, "act_block11.hex")

print(f"[*] 專案根目錄: {project_root}")
print(f"[*] 當前模式: {'Top-K Token 篩選 (192 Tokens)' if USE_TOPK else '連續切片前 192 Tokens (無 Top-K)'}")
print(f"[*] 輸出目標資料夾: {output_dir}")

# %% [2] 確認測試圖片就緒
if not os.path.exists(image_path):
    print(f"[*] 正在下載測試圖片至: {image_path} ...")
    cat_url = "https://upload.wikimedia.org/wikipedia/commons/4/4d/Cat_November_2010-1a.jpg"
    req = urllib.request.Request(cat_url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as response, open(image_path, 'wb') as out_file:
        out_file.write(response.read())
print(f"[+] 測試圖片已就緒: {image_path}")

# %% [3] 建立純 ReLU DeiT-Small 架構並載入微調權重 (.pth)
print(f"[*] 正在載入微調權重: {ckpt_path} ...")
if not os.path.exists(ckpt_path):
    raise FileNotFoundError(f"找不到權重檔：{ckpt_path}，請確認已放入 model/ 資料夾！")

# 微調時使用 CIFAR-100 (100類)，先建對應架構再將 12 層 GELU 替換為 ReLU
model = timm.create_model('deit_small_patch16_224', pretrained=False, num_classes=100)
for block in model.blocks:
    block.mlp.act = nn.ReLU()

state_dict = torch.load(ckpt_path, map_location="cpu")
model.load_state_dict(state_dict)
model.eval()
print("[+] 12 層全 ReLU 微調模型權重載入成功！")

# %% [4] 影像前處理與 Forward Hook 攔截 Block 11 輸入特徵 (與 Block 10 Attention 供 Top-K 使用)
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

raw_img = Image.open(image_path).convert('RGB')
input_tensor = preprocess(raw_img).unsqueeze(0)  # Shape: [1, 3, 224, 224]

captured = {}
def block11_hook_fn(module, input, output):
    captured['act'] = input[0].detach()  # Shape: [1, 197, 384]

# 若啟用 Top-K，攔截 Block 10 Self-Attention 的 QKV 來計算 [CLS] 對各 Patch 的注意力分數
def block10_qkv_hook_fn(module, input, output):
    attn_mod = model.blocks[10].attn
    B, N, C = input[0].shape
    num_heads = attn_mod.num_heads
    head_dim = C // num_heads
    qkv = output.reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    attn = (q * attn_mod.scale) @ k.transpose(-2, -1)
    attn = attn.softmax(dim=-1)
    # 計算所有 Head 平均後，[CLS] Token (index 0) 對 196 個 Patch Tokens (index 1~196) 的注意力分數
    cls_to_patch_score = attn[0, :, 0, 1:].mean(dim=0)  # Shape: [196]
    captured['cls_attn'] = cls_to_patch_score.detach()

h1 = model.blocks[11].mlp.register_forward_hook(block11_hook_fn)
h2 = model.blocks[10].attn.qkv.register_forward_hook(block10_qkv_hook_fn)

print("[*] 執行微調模型前向傳播推論 (Forward Pass)...")
with torch.no_grad():
    logits = model(input_tensor)
    pred_class = logits.argmax(dim=-1).item()
    confidence = torch.softmax(logits, dim=-1)[0, pred_class].item() * 100.0

h1.remove()
h2.remove()
print(f"[+] 推論完成！CIFAR-100 預測類別 ID: {pred_class}, 信心度: {confidence:.2f}%")

# %% [5] 提取 192 Tokens (支援無 Top-K 與 Top-K 切換) 並進行 INT8 對稱量化
full_tokens = captured['act'][0]  # Shape: [197, 384] (index 0 為 CLS, 1~196 為 Patches)

if not USE_TOPK:
    # 第一階段：直接依序取前 192 個 Tokens (index 0 ~ 191)，與原版驗證完全對齊
    raw_tokens = full_tokens[:192, :].contiguous()
else:
    # 第二階段：保留 Token 0 ([CLS])，並依 Block 10 Attention Score 選出 Top-191 重要 Patch
    topk_patch_indices = torch.topk(captured['cls_attn'], k=191, largest=True).indices + 1
    topk_patch_indices, _ = torch.sort(topk_patch_indices)  # 維持空間順序
    selected_indices = torch.cat([torch.tensor([0]), topk_patch_indices])  # 共 192 個 Token
    raw_tokens = full_tokens[selected_indices, :].contiguous()
    print(f"[*] Top-K 篩選完成：保留 CLS + {len(topk_patch_indices)} 個高注意力 Patch Tokens (總計 {raw_tokens.shape[0]} Tokens)")

max_val = raw_tokens.abs().max()
scale = 127.0 / max_val if max_val > 0 else 1.0
act_int8 = torch.clamp(torch.round(raw_tokens * scale), -128, 127).to(torch.int8)

print(f"[*] 特徵張量維度: {act_int8.shape}")
print(f"[*] 量化範圍檢視: min = {act_int8.min().item()}, max = {act_int8.max().item()}")

# %% [6] 導出為 Verilog Hex 格式 ($readmemh)
with open(hex_output_path, "w") as f:
    for t_idx in range(192):
        for ch_idx in range(384):
            val = int(act_int8[t_idx, ch_idx].item())
            f.write(f"{(val & 0xFF):02X}\n")
print(f"[+] act_block11.hex 導出成功 (192 x 384 = 73,728 筆)")

# %% [7] 軟體端 Golden Reference 計算與導出 (嚴格對齊硬體 RTL 規格)
SHIFT_BITS = 4
PRUNE_THRESHOLD = 500
HIDDEN_DIM = 384
FFN1_EXPAND_DIM = 1536
NUM_PE = 64
WORDS_PER_NEURON = 6

fc1_weight = model.blocks[11].mlp.fc1.weight.detach()  # [1536, 384]
fc2_weight = model.blocks[11].mlp.fc2.weight.detach()  # [384, 1536]

scale_w1 = 127.0 / fc1_weight.abs().max().item()
w1_int8 = torch.clamp(torch.round(fc1_weight * scale_w1), -128, 127).to(torch.int32).numpy()

scale_w2 = 127.0 / fc2_weight.abs().max().item()
w2_int8 = torch.clamp(torch.round(fc2_weight * scale_w2), -128, 127).to(torch.int32).numpy()

act_np = act_int8.to(torch.int32).numpy()

# 模擬 FFN1 Dense Engine + ReLU
dot_product = np.matmul(act_np, w1_int8.T)
shifted_val = dot_product >> SHIFT_BITS
relu_out = np.clip(shifted_val, 0, 127).astype(np.int8)

# 模擬 Energy Pruning Unit
total_energy_per_neuron = np.sum(relu_out.astype(np.int32), axis=0)
qualified_mask = total_energy_per_neuron > PRUNE_THRESHOLD
qualified_neuron_indices = np.where(qualified_mask)[0]

total_qualified = len(qualified_neuron_indices)
pruning_ratio = (1.0 - total_qualified / FFN1_EXPAND_DIM) * 100.0

print("\n" + "=" * 70)
print(f"[*] FFN1 總神經元數: {FFN1_EXPAND_DIM}")
print(f"[*] 通過門檻 (能量 > {PRUNE_THRESHOLD}) 之神經元數: {total_qualified} 顆")
print(f"[*] 剪枝跳過率 (Pruning / Skip Ratio): {pruning_ratio:.2f}%")

# 模擬 FFN2 Sparse Engine (Token 0 / Class Token 累加)
accum_sram = np.zeros(HIDDEN_DIM, dtype=np.int32)
token0_relu = relu_out[0].astype(np.int32)
for n_idx in qualified_neuron_indices:
    accum_sram += token0_relu[n_idx] * w2_int8[:, n_idx]

print(f"[+] Token 0 累積完成！SRAM[0] = {accum_sram[0]}, SRAM[63] = {accum_sram[63]}")

# 導出 Golden SRAM Hex 與合格神經元清單
golden_sram_hex_path = os.path.join(output_dir, "golden_sram_b11.hex")
golden_neurons_txt_path = os.path.join(output_dir, "golden_qualified_neurons.txt")

with open(golden_sram_hex_path, "w") as f:
    for val in accum_sram:
        f.write(f"{(int(val) & 0xFFFFFFFF):08X}\n")

with open(golden_neurons_txt_path, "w") as f:
    for n_idx in qualified_neuron_indices:
        f.write(f"{n_idx}\n")

# 導出硬體專用 512-bit 打包權重 Hex
ffn1_w_hex_path = os.path.join(output_dir, "ffn1_weight_b11_cat.hex")
ffn2_w_hex_path = os.path.join(output_dir, "ffn2_weight_sram_b11_cat.hex")

with open(ffn1_w_hex_path, "w") as f:
    for n_idx in range(FFN1_EXPAND_DIM):
        w_row = w1_int8[n_idx]
        for cyc in range(WORDS_PER_NEURON):
            chunk = w_row[cyc * NUM_PE : (cyc + 1) * NUM_PE]
            hex_word = "".join(f"{(int(val) & 0xFF):02X}" for val in reversed(chunk))
            f.write(hex_word + "\n")

with open(ffn2_w_hex_path, "w") as f:
    for n_idx in range(FFN1_EXPAND_DIM):
        w_col = w2_int8[:, n_idx]
        for cyc in range(WORDS_PER_NEURON):
            chunk = w_col[cyc * NUM_PE : (cyc + 1) * NUM_PE]
            hex_word = "".join(f"{(int(val) & 0xFF):02X}" for val in reversed(chunk))
            f.write(hex_word + "\n")

print(f"[+] 全部 5 個驗證檔已成功匯出至: {output_dir}")
print("=" * 70)