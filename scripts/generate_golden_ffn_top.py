# D:\DeiT_Pruning_Project\scripts\generate_golden_ffn_top.py
# [LEGACY / SMOKE TEST]
# 用途：初期 RTL 握手與時序驗證之人工測資（Dummy Test Vector）。
# 實體模型評估請參閱 extract_block11_act.py。
# %% [markdown]
# # DeiT-Small Decoupled FFN Accelerator Golden Reference (INT8)
# 計算 FFN1、ReLU、能量剪枝與 FFN2 稀疏累加數值


# ==============================================================================

# Description:
#   DeiT-Small FFN 模組端到端黃金數值產生器 (INT8 定點化模型)。
#   計算 FFN1 升維、ReLU 活化、能量剪枝裁決以及 FFN2 稀疏乘加累加值。
#
# Hardware Target:
#   作為硬體加速器之參考真值 (Ground Truth)，用於對齊驗收：
#   1. tb_deit_ffn_block_top.sv (包含 Ping-Pong Buffer 解耦驗證與直通模式)
#   2. tb_pingpong_buffer.sv (單元緩衝切換資料正確性比對)
# ==============================================================================

# %%
import numpy as np

def run_deit_ffn_golden_reference():
    print("=" * 70)
    print("   DeiT-Small Decoupled FFN Accelerator Golden Reference (INT8)   ")
    print("=" * 70)

    # -------------------------------------------------------------
    # 硬體參數配置 (嚴格對齊 SystemVerilog Top-level RTL)
    # -------------------------------------------------------------
    ACT_WIDTH = 8
    WEIGHT_WIDTH = 8
    ACC_WIDTH = 32
    SHIFT_BITS = 4
    PRUNE_THRESHOLD = 500
    NUM_TOKENS = 192
    HIDDEN_DIM = 384
    FFN1_EXPAND_DIM = 1536

    # 累加記憶體陣列 (對應硬體 Accumulation SRAM / Temp SRAM，寬度 384)
    accum_sram_mem = np.zeros(HIDDEN_DIM, dtype=np.int32)

    # -------------------------------------------------------------
    # 模組行為建模函式 (Functional Architectural Models)
    # -------------------------------------------------------------
    def ffn1_gemm_and_relu(a_val: int, w_val: int, tokens_cnt: int = NUM_TOKENS) -> np.ndarray:
        """
        [FFN1 Dense Engine + ReLU Activation]
        模擬 384 維度點積乘加 -> 右移 SHIFT_BITS -> ReLU 截斷為 INT8
        """
        dot_product = HIDDEN_DIM * a_val * w_val
        shifted_val = dot_product >> SHIFT_BITS
        relu_out = max(0, min(127, shifted_val))
        return np.full(tokens_cnt, relu_out, dtype=np.int8)

    def energy_pruning_eval(activations: np.ndarray, threshold: int = PRUNE_THRESHOLD) -> tuple[int, bool]:
        """
        [Energy Pruning Unit]
        累計 192 個 Token 的活化總能量，評估是否大於門檻
        """
        total_energy = int(np.sum(activations))
        is_qualified = total_energy > threshold
        return total_energy, is_qualified

    def ffn2_sparse_gemm_accum(token_act: int, ffn2_weights: np.ndarray, current_sram: np.ndarray) -> np.ndarray:
        """
        [FFN2 Sparse Engine]
        吃進 Buffer 讀出的 Token 活化值與 FFN2 權重進行矩陣乘加，並累加進 Accumulation SRAM
        """
        prod = token_act * ffn2_weights.astype(np.int32)
        return current_sram + prod

    # -------------------------------------------------------------
    # 測試情境評估排程 (對齊硬體 Testbench 之測試順序)
    # -------------------------------------------------------------
    neuron_eval_sequence = [
        {"neuron_idx": 5, "name": "Neuron 5 (First Qualified Neuron)"},
        {"neuron_idx": 6, "name": "Neuron 6 (Pruned / Zero Energy Negative Case)"},
        {"neuron_idx": 8, "name": "Neuron 8 (Multi-Neuron Accumulation Step)"}
    ]

    for item in neuron_eval_sequence:
        n_idx = item["neuron_idx"]
        print(f"\n>>> [Evaluation Started] {item['name']}")

        # ---------------------------------------------------------
        # 步驟 1: FFN1 密集層乘加與 ReLU 活化 (FFN1 Dense Engine + ReLU)
        # ---------------------------------------------------------
        if n_idx == 5:
            acts = np.zeros(NUM_TOKENS, dtype=np.int8)
            for pack in range(48):
                acts[pack * 4 + 0] = 48
                acts[pack * 4 + 1] = 96
                acts[pack * 4 + 2] = 0
                acts[pack * 4 + 3] = 0
            print(f"[FFN1 Dense Engine] 192 tokens streamed. Pack pattern: [48, 96, 0, 0] x 48")
        elif n_idx == 6:
            acts = np.zeros(NUM_TOKENS, dtype=np.int8)
            print(f"[FFN1 Dense Engine] 192 tokens streamed with all-zero features.")
        elif n_idx == 8:
            acts = np.zeros(NUM_TOKENS, dtype=np.int8)
            for pack in range(48):
                acts[pack * 4 + 0] = 24  # a=1, w=1 -> 384 >> 4 = 24
                acts[pack * 4 + 1] = 96  # a=2, w=2 -> 1536 >> 4 = 96
                acts[pack * 4 + 2] = 0
                acts[pack * 4 + 3] = 0
            print(f"[FFN1 Dense Engine] 192 tokens streamed. Token 0 target act = 24")

        # ---------------------------------------------------------
        # 步驟 2: 能量累加與剪枝裁決 (Energy Pruning Unit)
        # ---------------------------------------------------------
        energy, qualified = energy_pruning_eval(acts, PRUNE_THRESHOLD)
        print(f"[Pruning Unit]     Evaluated Energy = {energy} | Threshold = {PRUNE_THRESHOLD}")

        if not qualified:
            print(f"[Pruning Unit]     Decision: PRUNED (Drop Neuron {n_idx}). FFN2 Compute Engine bypassed.")
            continue

        print(f"[Pruning Unit]     Decision: QUALIFIED (Pass Neuron {n_idx} to Sparse Pipeline).")

        # ---------------------------------------------------------
        # 步驟 3: Ping-Pong 緩衝解耦 (Ping-Pong Buffer Latch)
        # ---------------------------------------------------------
        token0_act = int(acts[0])
        print(f"[Ping-Pong Buffer] Latching Token 0 activation: {token0_act}")

        # ---------------------------------------------------------
        # 步驟 4: FFN2 稀疏乘加與 SRAM 累加 (FFN2 Sparse Engine)
        # ---------------------------------------------------------
        ffn2_w = np.zeros(HIDDEN_DIM, dtype=np.int8)
        if n_idx == 5:
            ffn2_w[0] = 107
            ffn2_w[63] = -18
        elif n_idx == 8:
            ffn2_w[0] = -40
            ffn2_w[63] = -46

        accum_sram_mem = ffn2_sparse_gemm_accum(token0_act, ffn2_w, accum_sram_mem)

        print(f"[FFN2 Engine]      Page 0 Computation Complete:")
        w0_val = int(ffn2_w[0])
        w63_val = int(ffn2_w[63])
        print(f"                   PE[0]  delta = {token0_act} * {w0_val} = {token0_act * w0_val}")
        print(f"                   PE[63] delta = {token0_act} * {w63_val} = {token0_act * w63_val}")
        print(f"[Accumulation SRAM] Current Page 0 State:")
        print(f"                   SRAM PE[0]  = {accum_sram_mem[0]}")
        print(f"                   SRAM PE[63] = {accum_sram_mem[63]}")

    print("\n" + "=" * 70)
    print("   End-to-End Golden Generation Summary")
    print("=" * 70)
    print(f"Final SRAM Accumulation Ground Truth (Page 0):")
    print(f"  PE[0]  = {accum_sram_mem[0]}")
    print(f"  PE[63] = {accum_sram_mem[63]}")
    print("=" * 70)

# %%
# 直接執行主運算
run_deit_ffn_golden_reference()