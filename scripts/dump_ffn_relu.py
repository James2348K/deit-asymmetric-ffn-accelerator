#%% [Cell 1: 載入模型與更換激活函數] (最耗時，只需執行一次)
import os
import torch
import torch.nn as nn
import timm

# 1. 確保 output/golden 目錄存在
golden_dir = os.path.join(os.path.dirname(__file__), "..", "golden_data")
os.makedirs(golden_dir, exist_ok=True)

print("正在載入 DeiT-Small 預訓練模型...")
# 載入論文使用的基準 DeiT-S 模型架構與預訓練權重
model = timm.create_model("deit_small_patch16_224", pretrained=True)
model.eval()

# 2. 依照論文做法：把第 11 層 FFN 的 GELU 換成 ReLU
print("正在將 Block 11 的激勵函數由 GELU 替換為 ReLU...")
target_block = model.blocks[11]
target_block.mlp.act = nn.ReLU()

#%% [Cell 2: 執行推論並萃取特徵] (隨時按 Run Cell 換不同輸入測試)

# 3. 抓取通過 ReLU 後的數值（即進入 FFN2 前的特徵矩陣）
captured = {}
def hook_fn(module, input, output):
    captured["relu_out"] = output.detach()

hook_handle = target_block.mlp.act.register_forward_hook(hook_fn)

# 4. 建立一筆假圖片輸入 (Batch=1, Channels=3, 224x224) 跑一次推論
print("執行一次推論 (Forward)...")
dummy_img = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    _ = model(dummy_img)

hook_handle.remove()

# 5. 分析矩陣稀疏度 (Sparsity)
relu_out = captured["relu_out"].squeeze(0)  # 維度形狀: [Tokens, 1536] (197, 1536)
zero_elements = (relu_out == 0).sum().item()
total_elements = relu_out.numel()
sparsity = (zero_elements / total_elements) * 100

print("\n=== 萃取成功 ===")
print(f"矩陣大小 (Tokens x Hidden_Dim): {relu_out.shape}")
print(f"0 的數量: {zero_elements} / {total_elements}")
print(f"稀疏度 (Sparsity): {sparsity:.2f}% (這就是論文硬體能跳過 FFN2 計算的原因！)")

#%% [Cell 3: 存檔與轉檔] (改存檔格式時，只按這一塊的 Run Cell)
# 6. 存成純文字檔，這就是你 RTL Testbench 的 Golden Data
txt_path = os.path.join(golden_dir, "ffn_post_activation_b11.txt")
with open(txt_path, "w") as f:
    for token_row in relu_out.numpy():
        f.write(" ".join(f"{val:.4f}" for val in token_row) + "\n")

print(f"Golden Data 已成功存到: {txt_path}\n")
# %%
