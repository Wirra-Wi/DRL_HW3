# HW3 DQN 作業理解報告

## 作業核心

本作業共 3 個主要部分 (計 100%)，外加 1 個加分題。每個部分在 `hw3_dqn.ipynb` 中均有對應的實現與可視化。

---

## HW3-1: 靜態模式下的樸素 DQN [30%]

### 實現說明

**基本 DQN 實現** (`BasicDQN` 類別):
```python
輸入層: 64 維 (4x4x4 Gridworld 狀態展平)
隱藏層 1: 150 個神經元 + ReLU
隱藏層 2: 100 個神經元 + ReLU
輸出層: 4 個 Q 值 (四個方向)
```

**核心訓練機制** (不使用 Replay Buffer):
- ε-貪心策略選擇動作
- 每步直接計算目標 Q 值: `Y = reward + γ * max(Q(s', a))`
- MSE 損失: `L = (Q(s, a) - Y)²`
- Adam 優化器更新權重

**在 Gridworld 上的特點**:
- `static` 模式: 環境固定，便於學習基本 DQN 原理
- 無須目標網路，訓練時間較短
- Loss 曲線可反映學習進度

### 理解要點

1. **為什麼基本 DQN 需要改進?**
   - 容易過度估計未來回報
   - 訓練不穩定，收斂困難
   - 樣本之間相關性高，難以泛化

2. **Experience Replay 的作用**:
   - 打破時序相關性: 隨機抽樣訓練樣本
   - 提高樣本利用率: 重複使用存儲的經驗
   - 穩定目標計算: 避免非平穩分佈

### 代碼位置
- Notebook 第 5-6 單元: Naive DQN 訓練與可視化
- Python `train_dqn()` 函式: `use_replay=False, use_target=False`

---

## HW3-2: 玩家模式增強版 DQN 變體 [40%]

### 實現方式

#### **Double DQN**

**問題**: 基本 DQN 傾向於過度估計 Q 值，因為使用同一網路選擇與評估動作

**解決方案**:
- 用主網路 Q(s', a*) 選擇下一步最優動作 `a* = argmax Q(s', a)`
- 用目標網路評估該動作的價值: `Y = r + γ * Q_target(s', a*)`
- 分離選擇與評估，降低樂觀偏差

**代碼核心**:
```python
# compute_targets() 中
next_actions = model(next_states).argmax(dim=1, keepdim=True)
next_q = target_model(next_states).gather(1, next_actions)
```

#### **Dueling DQN**

**問題**: 基本 DQN 直接輸出 Q(s, a)，無法分離狀態價值與動作優勢

**解決方案**:
- 將神經網路分為兩部分:
  - **Value Stream**: 計算狀態價值 `V(s)`
  - **Advantage Stream**: 計算動作優勢 `A(s, a) = Q(s, a) - V(s)`
- 合成 Q 值: `Q(s, a) = V(s) + (A(s, a) - mean(A(s, .)))`
- Mean 中心化確保穩定性

**代碼核心**:
```python
class DuelingDQN(nn.Module):
    value = V(s)              # 狀態價值
    advantage = A(s, a)       # 動作優勢
    return V + A - A.mean()   # 穩定化合成
```

### 效果比較

| 方面 | Naive DQN | Double DQN | Dueling DQN |
|------|-----------|-----------|------------|
| **Q 過估計** | 嚴重 | 改善 | 改善 |
| **收斂速度** | 較慢 | 中等 | 中等~快 |
| **狀態分辨** | 一般 | 一般 | 更強 |
| **複雜度** | 低 | 中 | 中 |

### 為什麼在 `player` 模式測試?
- `player` 模式環境變化大，考驗泛化能力
- Double/Dueling DQN 的改進在複雜環境下更明顯

### 代碼位置
- Notebook 第 8-9 單元: Double DQN 與 Dueling DQN 訓練
- Python 中: `double_dqn=True` / `DuelingDQN` 類別

---

## HW3-3: 隨機模式增強 DQN + 訓練技巧 [30%]

### 要求
- ✅ 將 PyTorch DQN 轉換為 Keras 或 PyTorch Lightning
- ✅ 加入訓練技巧 (梯度裁切、學習率排程等)
- ✅ 在 `random` 模式下測試

### 框架轉換方案

#### **方案 A: Keras DQN** (已實現)

**Keras 模型定義**:
```python
model = tf.keras.Sequential([
    layers.Dense(150, activation='relu', input_shape=(64,)),
    layers.Dense(100, activation='relu'),
    layers.Dense(4, activation='linear')
])
```

**Keras 訓練優勢**:
- 高階 API，代碼更簡潔
- 內建批量規範化、Dropout 等正則化工具
- 梯度裁切、早停等特性易於集成

**實現的訓練技巧**:

1. **梯度裁切** (`clipnorm=1.0`):
   ```python
   optimizer = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
   ```
   - 防止梯度爆炸
   - 穩定長序列訓練

2. **Learning Rate Scheduling**:
   ```python
   lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
       initial_learning_rate=1e-3,
       decay_steps=1000,
       decay_rate=0.96
   )
   ```
   - 前期快速學習，後期精細調整
   - 避免震盪

3. **Experience Replay Buffer**:
   - 隨機抽樣打破時序相關性
   - 批量訓練提升效率

#### **方案 B: PyTorch Lightning** (可選擴展)

PyTorch Lightning 可進一步提升代碼結構:
```python
class DQNLightning(pl.LightningModule):
    def training_step(self, batch, batch_idx):
        # 訓練邏輯
        return loss
    
    def configure_optimizers(self):
        # 優化器 + 排程器
        return optimizer, scheduler
```

### 為什麼在 `random` 模式測試?
- `random` 模式環境高度隨機，考驗通用性
- 多樣化的經驗幫助模型學習魯棒性

### 訓練穩定化要點

| 技巧 | 作用 | 實現方式 |
|------|------|--------|
| **梯度裁切** | 防止梯度爆炸 | `clipnorm=1.0` |
| **學習率衰減** | 精細調整權重 | `ExponentialDecay` 或 `LambdaLR` |
| **Target Network** | 穩定目標 Q 值 | 定期同步主網參數 |
| **Replay Buffer** | 降低方差 | 大容量隨機抽樣 |
| **Batch Norm** | 正則化激活 | 層間加入 BN |

### 代碼位置
- Python `build_keras_dqn()` / `train_keras_dqn()`
- 可在 Jupyter 中補充 PyTorch Lightning 版本

---

## HW3-4: 加分題 - Rainbow DQN (可選)

整合所有改進:
- Double DQN
- Dueling DQN
- Prioritized Experience Replay
- Multi-step returns
- Noisy Networks
- Distributional RL

---

## 檔案與執行

### 提供的文件
- `hw3_dqn.ipynb`: 互動式 Notebook (推薦，包含可視化)
- `hw3_report.md`: 此報告
- `example.ipynb`、`GridBoard.py`、`Gridworld.py`： 範例程式

### 執行方式
```bash
# 方案 1: Notebook (推薦，可看到圖表)
jupyter notebook hw3_dqn.ipynb

# 方案 2: Python 指令列
python hw3_dqn.py
```

### Notebook 結構
1. 第 5-6 單元: HW3-1 Naive DQN (靜態模式)
2. 第 7-8 單元: HW3-2 Double/Dueling DQN (玩家模式)
3. 第 9-10 單元: HW3-3 Keras DQN (隨機模式)
4. 第 11+ 單元: 可視化與比較

---

## 核心理解總結

### 為什麼需要多個 DQN 變體?

| 版本 | 解決的問題 | 適用場景 |
|------|---------|--------|
| **Naive DQN** | 概念驗證 | 簡單環境，學習基礎 |
| **+ Replay** | 樣本相關性 | 中等難度 |
| **+ Target** | Q 値震盪 | 較複雜環境 |
| **Double DQN** | Q 過估計 | 高風險應用 |
| **Dueling DQN** | 狀態分辨 | 狀態重要度不同 |
| **Keras/Lightning** | 訓練效率 | 生產部署 |

### 三大外在改進

1. **算法層面** (Double/Dueling): 改進 Q 值估計與網路架構
2. **訓練層面** (Replay/Target): 穩定目標與降低方差
3. **框架層面** (Keras/Lightning): 利用高階工具加入正則化技巧

---

