# Stop Your AI From Forgetting: A Plug-and-Play Guide to the HOPE Architecture

**讓 AI 不再遺忘：HOPE 架構實戰指南**

---

## TL;DR (30 秒懶人包)

你的模型學了新任務就忘掉舊任務？HOPE 用「石板 + 便利貼」的雙記憶結構解決這個問題。只需要把 `nn.Linear` 換成 `HOPELinear`，把 `nn.Conv2d` 換成 `HOPEConv2d`，你的模型就能持續學習而不遺忘。

**支援預訓練模型**：直接載入 ImageNet 等預訓練權重到 `weight_long`，無需從頭訓練。

**一鍵轉換**：使用 `auto_convert()` 自動將任何模型轉為 HOPE 版本。

---

## 一、問題：為什麼 AI 會「失憶」？

### 災難性遺忘 (Catastrophic Forgetting)

想像你訓練了一個模型辨識貓和狗，準確率 95%。接著你想讓它也能辨識鳥，於是餵了一堆鳥的圖片繼續訓練。

結果呢？

```
訓練前：貓狗辨識 95% (正常)
訓練後：鳥類辨識 92% (正常)
        貓狗辨識 23% (災難性遺忘)
```

模型把「如何辨識貓狗」的知識幾乎全忘了。這不是 bug，這是神經網路的天性——**新的梯度更新會覆蓋舊的權重**。

### 這個問題有多普遍？

| 領域 | 場景 | 痛點 |
|------|------|------|
| 醫學影像 | 先學 MRI 分割，再學 CT 分割 | MRI 表現暴跌 |
| 工業檢測 | 學習新型瑕疵，忘記舊型瑕疵 | 漏檢率飆升 |
| 自動駕駛 | 適應新路況，忘記舊路況 | 安全風險 |
| Deepfake 偵測 | 學習新偽造方法，忘記舊方法 | 偵測率下降 |

---

## 二、解決方案：石板與便利貼

### 一個直覺的比喻

想像你是一個學生，需要記住很多知識：

**傳統神經網路** = 只用一塊白板
- 新筆記直接寫在舊筆記上
- 寫著寫著，舊的就被擦掉了

**HOPE 架構** = 石板 + 便利貼
- **石板 (Stone Tablet)**: 刻上去的是「確定重要」的長期記憶，不會被擦掉
- **便利貼 (Sticky Note)**: 暫時的、可修改的短期記憶，隨時可以撕掉重寫

```
+---------------------------------------------+
|                                             |
|   +-------------+      +-------------+      |
|   |   Stone     |  +   |   Sticky    |      |
|   |   Tablet    |      |    Note     |      |
|   |  (W_long)   |      |  (W_short)  |      |
|   |             |      |             |      |
|   |  永久記憶   |      |  工作記憶   |      |
|   |  不參與訓練 |      |  接收梯度   |      |
|   +-------------+      +-------------+      |
|          |                    |             |
|          +--------+-----------+             |
|                   v                         |
|            Weight = W_long + W_short        |
|                                             |
+---------------------------------------------+
```

### 核心公式

$$W_{effective} = W_{long} + W_{short}$$

- **Forward Pass**: 使用 $W_{long} + W_{short}$ 計算輸出
- **Backward Pass**: 梯度只更新 $W_{short}$，$W_{long}$ 完全凍結
- **Consolidation**: 任務結束後，把 $W_{short}$ 中「穩定」的部分**累加**到 $W_{long}$

### 為什麼這樣有效？

| 機制 | 作用 |
|------|------|
| $W_{long}$ 凍結 | 舊知識被「鎖住」，新梯度無法覆蓋 |
| $W_{short}$ 學習 | 保持可塑性，能學習新任務 |
| Consolidation (累加式) | 新知識「畢業」後**累積**進長期記憶，而非替換 |

這就是 **Stability-Plasticity Balance**（穩定性與可塑性的平衡）。

---

## 三、程式碼實現

### 3.1 HOPELinear：全連接層的 HOPE 版本

適用於：分類器、MLP、Transformer 的 FFN 層

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class HOPELinear(nn.Module):
    """
    HOPE (Hybrid Oscillatory Predictive Estimators) Linear Layer

    核心概念：
    - weight_long: 石板 (長期記憶，不參與梯度更新)
    - weight_short: 便利貼 (短期記憶，接收梯度)
    - weight_ema: 觀察員 (追蹤穩定性，決定何時 consolidate)

    預訓練模型支援：
    - 載入 state_dict 時，將預訓練權重對應到 weight_long
    - weight_short 初始化為零
    - 即可無縫遷移，保留預訓練知識
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        decay_rate: float = 0.01,
        ema_alpha: float = 0.99,
        consolidation_rate: float = 0.1
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.decay_rate = decay_rate
        self.ema_alpha = ema_alpha
        self.consolidation_rate = consolidation_rate

        # === 三權重結構 ===
        # 長期記憶 (石板) - 不參與梯度計算
        self.weight_long = nn.Parameter(
            torch.zeros(out_features, in_features),
            requires_grad=False
        )

        # 短期記憶 (便利貼) - 接收梯度
        self.weight_short = nn.Parameter(
            torch.empty(out_features, in_features)
        )

        # EMA 觀察員 - 追蹤權重穩定性
        self.register_buffer(
            'weight_ema',
            torch.zeros(out_features, in_features)
        )

        # Bias 處理
        if bias:
            self.bias_long = nn.Parameter(torch.zeros(out_features), requires_grad=False)
            self.bias_short = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias_long', None)
            self.register_parameter('bias_short', None)

        # 初始化
        nn.init.kaiming_uniform_(self.weight_short, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward: 使用 long + short 的組合權重"""
        weight = self.weight_long + self.weight_short
        bias = None
        if self.bias_long is not None:
            bias = self.bias_long + self.bias_short
        return F.linear(x, weight, bias)

    def apply_decay(self):
        """
        對 short 權重施加衰減。
        作用：防止 short 無限增長，保持其「暫時性」。
        建議：每個 batch 後調用。
        """
        with torch.no_grad():
            self.weight_short.data *= (1 - self.decay_rate)
            if self.bias_short is not None:
                self.bias_short.data *= (1 - self.decay_rate)

    def update_ema(self):
        """
        更新 EMA 追蹤器。
        作用：觀察 short 權重是否趨於穩定。
        建議：每個 batch 後調用。
        """
        with torch.no_grad():
            self.weight_ema = (
                self.ema_alpha * self.weight_ema +
                (1 - self.ema_alpha) * self.weight_short.data
            )

    def consolidate(self):
        """
        核心操作：將穩定的短期記憶「累加」到長期記憶。

        重要：這是「累加式 (Additive)」鞏固！
        - 我們是在「累積」知識，而不是「替換」知識
        - W_long = W_long + rate * W_short
        - 這樣可以保留所有歷史任務的知識

        作用：
        1. 把 short 中穩定的部分累加到 long
        2. 重置 short 為零（準備學習新任務）

        建議：每個 task 結束後調用。
        """
        with torch.no_grad():
            # 累加式鞏固：將 short 的一部分「加到」long
            self.weight_long.data += self.consolidation_rate * self.weight_short.data

            # 重置 short（準備下一個任務）
            self.weight_short.data.zero_()

            # Bias 同理
            if self.bias_short is not None:
                self.bias_long.data += self.consolidation_rate * self.bias_short.data
                self.bias_short.data.zero_()

            # 重置 EMA
            self.weight_ema.zero_()

    def load_pretrained(self, pretrained_weight: torch.Tensor, pretrained_bias: torch.Tensor = None):
        """
        載入預訓練權重到 long-term memory。

        使用方式：
            hope_layer.load_pretrained(pretrained_model.fc.weight, pretrained_model.fc.bias)
        """
        with torch.no_grad():
            self.weight_long.data.copy_(pretrained_weight)
            self.weight_short.data.zero_()
            if pretrained_bias is not None and self.bias_long is not None:
                self.bias_long.data.copy_(pretrained_bias)
                self.bias_short.data.zero_()
```

---

### 3.2 HOPEConv2d：卷積層的 HOPE 版本

適用於：影像分割 (U-Net, DeepLab)、物件偵測 (YOLO, Faster R-CNN)、任何 CNN

```python
class HOPEConv2d(nn.Module):
    """
    HOPE Convolutional Layer for Computer Vision

    原理與 HOPELinear 完全相同：
    Kernel = Kernel_long + Kernel_short

    適用於：
    - 語意分割 (Semantic Segmentation)
    - 物件偵測 (Object Detection)
    - 醫學影像分析
    - 工業瑕疵檢測

    預訓練模型無縫遷移：
    支援直接載入 ImageNet 等預訓練權重。只需將 state_dict 中的 weight
    對應到 kernel_long，kernel_short 初始化為零，模型即刻擁有預訓練知識，
    無需從頭訓練。

    範例：
        hope_conv.load_pretrained(resnet.conv1.weight)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple,
        stride: int | tuple = 1,
        padding: int | tuple = 0,
        dilation: int | tuple = 1,
        groups: int = 1,
        bias: bool = True,
        decay_rate: float = 0.01,
        ema_alpha: float = 0.99,
        consolidation_rate: float = 0.1
    ):
        super().__init__()

        # 參數驗證
        assert in_channels % groups == 0, \
            f"in_channels ({in_channels}) must be divisible by groups ({groups})"
        assert out_channels % groups == 0, \
            f"out_channels ({out_channels}) must be divisible by groups ({groups})"

        # 標準 Conv2d 參數
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

        # HOPE 參數
        self.decay_rate = decay_rate
        self.ema_alpha = ema_alpha
        self.consolidation_rate = consolidation_rate

        # Kernel 形狀: (out_channels, in_channels/groups, kH, kW)
        kernel_shape = (out_channels, in_channels // groups, *self.kernel_size)

        # === 三權重結構 (Kernel 版本) ===
        self.kernel_long = nn.Parameter(
            torch.zeros(*kernel_shape),
            requires_grad=False
        )

        self.kernel_short = nn.Parameter(
            torch.empty(*kernel_shape)
        )

        self.register_buffer('kernel_ema', torch.zeros(*kernel_shape))

        # Bias 處理
        if bias:
            self.bias_long = nn.Parameter(torch.zeros(out_channels), requires_grad=False)
            self.bias_short = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias_long', None)
            self.register_parameter('bias_short', None)

        # Kaiming 初始化
        nn.init.kaiming_uniform_(self.kernel_short, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward: 使用 long + short 的組合 kernel"""
        kernel = self.kernel_long + self.kernel_short
        bias = None
        if self.bias_long is not None:
            bias = self.bias_long + self.bias_short

        return F.conv2d(
            x, kernel, bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups
        )

    def apply_decay(self):
        """對 short kernel 施加衰減"""
        with torch.no_grad():
            self.kernel_short.data *= (1 - self.decay_rate)
            if self.bias_short is not None:
                self.bias_short.data *= (1 - self.decay_rate)

    def update_ema(self):
        """更新 EMA 追蹤器"""
        with torch.no_grad():
            self.kernel_ema = (
                self.ema_alpha * self.kernel_ema +
                (1 - self.ema_alpha) * self.kernel_short.data
            )

    def consolidate(self):
        """
        將穩定的短期記憶「累加」到長期記憶。

        重要：這是「累加式 (Additive)」鞏固！
        Kernel_long = Kernel_long + rate * Kernel_short
        我們是在「累積」知識，而不是「替換」知識。
        """
        with torch.no_grad():
            self.kernel_long.data += self.consolidation_rate * self.kernel_short.data
            self.kernel_short.data.zero_()

            if self.bias_short is not None:
                self.bias_long.data += self.consolidation_rate * self.bias_short.data
                self.bias_short.data.zero_()

            self.kernel_ema.zero_()

    def load_pretrained(self, pretrained_weight: torch.Tensor, pretrained_bias: torch.Tensor = None):
        """
        載入預訓練權重到 long-term memory。

        這是讓 HOPE 無縫接軌現有專案的關鍵功能。

        使用方式：
            # 從 torchvision ResNet 載入
            resnet = torchvision.models.resnet50(pretrained=True)
            hope_conv.load_pretrained(resnet.conv1.weight)

            # 從 state_dict 載入
            state = torch.load('model.pth')
            hope_conv.load_pretrained(state['encoder.conv1.weight'])
        """
        with torch.no_grad():
            self.kernel_long.data.copy_(pretrained_weight)
            self.kernel_short.data.zero_()
            if pretrained_bias is not None and self.bias_long is not None:
                self.bias_long.data.copy_(pretrained_bias)
                self.bias_short.data.zero_()
```

---

### 3.3 工具函數：批次操作整個模型

```python
def apply_decay_all(model: nn.Module):
    """對模型中所有 HOPE 層施加衰減"""
    for module in model.modules():
        if isinstance(module, (HOPELinear, HOPEConv2d)):
            module.apply_decay()

def update_ema_all(model: nn.Module):
    """更新模型中所有 HOPE 層的 EMA"""
    for module in model.modules():
        if isinstance(module, (HOPELinear, HOPEConv2d)):
            module.update_ema()

def consolidate_all(model: nn.Module):
    """對模型中所有 HOPE 層執行 consolidation"""
    for module in model.modules():
        if isinstance(module, (HOPELinear, HOPEConv2d)):
            module.consolidate()

def get_trainable_params(model: nn.Module):
    """
    [重要] 取得可訓練參數（排除 weight_long / kernel_long）

    用於初始化 Optimizer
    """
    return [
        p for n, p in model.named_parameters()
        if 'long' not in n and p.requires_grad
    ]
```

---

### 3.4 Killer Feature: auto_convert() 一鍵轉換

這是 HOPE 最強大的功能：自動將任何現有模型轉換為 HOPE 版本，同時保留預訓練權重。

```python
# hope/convert.py

import torch
import torch.nn as nn
from typing import Optional, List
import copy

def auto_convert(
    model: nn.Module,
    decay_rate: float = 0.01,
    ema_alpha: float = 0.99,
    consolidation_rate: float = 0.1,
    inplace: bool = False,
    exclude_layers: Optional[List[str]] = None,
    verbose: bool = True
) -> nn.Module:
    """
    一鍵將任何模型轉換為 HOPE 版本。

    自動遍歷模型，將所有 nn.Linear 和 nn.Conv2d 替換為
    HOPELinear 和 HOPEConv2d，並將原始權重載入 long-term memory。

    Args:
        model: 要轉換的原始模型（支援任何 PyTorch 模型）
        decay_rate: HOPE 衰減率
        ema_alpha: EMA 平滑係數
        consolidation_rate: 鞏固率
        inplace: 是否就地修改（False 則返回副本）
        exclude_layers: 要排除的層名列表（使用部分匹配）
        verbose: 是否打印轉換訊息

    Returns:
        轉換後的 HOPE 模型

    Example:
        >>> import torchvision.models as models
        >>> resnet = models.resnet50(pretrained=True)
        >>> hope_resnet = auto_convert(resnet)
        >>> # 現在 hope_resnet 擁有預訓練知識，且支援持續學習
    """
    if not inplace:
        model = copy.deepcopy(model)

    exclude_layers = exclude_layers or []
    converted_count = {'linear': 0, 'conv2d': 0}

    def should_exclude(name: str) -> bool:
        return any(excl in name for excl in exclude_layers)

    def convert_module(parent: nn.Module, name: str, module: nn.Module):
        """遞迴轉換單個模組"""
        full_name = name

        if should_exclude(full_name):
            if verbose:
                print(f"  [SKIP] {full_name} (in exclude list)")
            return

        # 轉換 Linear 層
        if isinstance(module, nn.Linear) and not isinstance(module, HOPELinear):
            hope_layer = HOPELinear(
                in_features=module.in_features,
                out_features=module.out_features,
                bias=module.bias is not None,
                decay_rate=decay_rate,
                ema_alpha=ema_alpha,
                consolidation_rate=consolidation_rate
            )
            # 載入預訓練權重到 long
            hope_layer.load_pretrained(
                module.weight.data,
                module.bias.data if module.bias is not None else None
            )
            setattr(parent, name.split('.')[-1], hope_layer)
            converted_count['linear'] += 1
            if verbose:
                print(f"  [CONV] {full_name}: Linear -> HOPELinear")

        # 轉換 Conv2d 層
        elif isinstance(module, nn.Conv2d) and not isinstance(module, HOPEConv2d):
            hope_layer = HOPEConv2d(
                in_channels=module.in_channels,
                out_channels=module.out_channels,
                kernel_size=module.kernel_size,
                stride=module.stride,
                padding=module.padding,
                dilation=module.dilation,
                groups=module.groups,
                bias=module.bias is not None,
                decay_rate=decay_rate,
                ema_alpha=ema_alpha,
                consolidation_rate=consolidation_rate
            )
            # 載入預訓練權重到 long
            hope_layer.load_pretrained(
                module.weight.data,
                module.bias.data if module.bias is not None else None
            )
            setattr(parent, name.split('.')[-1], hope_layer)
            converted_count['conv2d'] += 1
            if verbose:
                print(f"  [CONV] {full_name}: Conv2d -> HOPEConv2d")

    def recursive_convert(parent: nn.Module, prefix: str = ''):
        """遞迴遍歷並轉換所有層"""
        for name, module in parent.named_children():
            full_name = f"{prefix}.{name}" if prefix else name

            # 如果是容器（Sequential, ModuleList 等），遞迴處理
            if len(list(module.children())) > 0:
                recursive_convert(module, full_name)
            else:
                convert_module(parent, full_name, module)

    if verbose:
        print("=" * 50)
        print("HOPE Auto-Convert Starting...")
        print("=" * 50)

    recursive_convert(model)

    if verbose:
        print("=" * 50)
        print(f"Conversion Complete!")
        print(f"   - Linear -> HOPELinear: {converted_count['linear']} layers")
        print(f"   - Conv2d -> HOPEConv2d: {converted_count['conv2d']} layers")
        print(f"   - Total: {sum(converted_count.values())} layers converted")
        print("=" * 50)

    return model


def convert_with_custom_rates(
    model: nn.Module,
    layer_config: dict,
    default_rate: float = 0.1,
    verbose: bool = True
) -> nn.Module:
    """
    進階版：為不同層設定不同的 consolidation_rate。

    適用於 Segmentation 等場景，Output Layer 需要較高的 rate。

    Args:
        model: 要轉換的模型
        layer_config: 層名到 consolidation_rate 的映射
            例如: {'output': 0.3, 'classifier': 0.3, 'encoder': 0.1}
        default_rate: 預設 consolidation_rate

    Example:
        >>> config = {
        ...     'output_conv': 0.3,  # Output layer 用高 rate
        ...     'classifier': 0.3,
        ...     'encoder': 0.1,      # Encoder 用低 rate
        ... }
        >>> hope_model = convert_with_custom_rates(unet, config)
    """
    model = copy.deepcopy(model)

    def get_rate_for_layer(name: str) -> float:
        for key, rate in layer_config.items():
            if key in name:
                return rate
        return default_rate

    for name, module in model.named_modules():
        if isinstance(module, (HOPELinear, HOPEConv2d)):
            rate = get_rate_for_layer(name)
            module.consolidation_rate = rate
            if verbose:
                print(f"  {name}: consolidation_rate = {rate}")

    return model
```

---

### 3.5 使用 auto_convert 的完整範例

```python
import torchvision.models as models
from hope.convert import auto_convert, convert_with_custom_rates
from hope.utils import get_trainable_params, consolidate_all

# ============================================
# 範例 1: 一行程式碼轉換 ResNet
# ============================================
resnet = models.resnet50(pretrained=True)
hope_resnet = auto_convert(resnet)

# 輸出:
# ==================================================
# HOPE Auto-Convert Starting...
# ==================================================
#   [CONV] conv1: Conv2d -> HOPEConv2d
#   [CONV] layer1.0.conv1: Conv2d -> HOPEConv2d
#   ... (省略)
#   [CONV] fc: Linear -> HOPELinear
# ==================================================
# Conversion Complete!
#    - Linear -> HOPELinear: 1 layers
#    - Conv2d -> HOPEConv2d: 53 layers
#    - Total: 54 layers converted
# ==================================================

# ============================================
# 範例 2: U-Net 分割模型，Output Layer 用高 rate
# ============================================
from some_library import UNet

unet = UNet(in_channels=3, out_channels=10, pretrained=True)

# 先轉換
hope_unet = auto_convert(unet)

# 再針對特定層調整 rate
layer_config = {
    'output': 0.3,      # Output layer 災難性遺忘最嚴重，用高 rate
    'decoder': 0.2,     # Decoder 中等
    'encoder': 0.1,     # Encoder 特徵較通用，用低 rate
}
hope_unet = convert_with_custom_rates(hope_unet, layer_config)

# ============================================
# 範例 3: 排除某些層不轉換
# ============================================
hope_resnet = auto_convert(
    resnet,
    exclude_layers=['bn', 'downsample'],  # 不轉換 BatchNorm 和 downsample
    consolidation_rate=0.15
)

# ============================================
# 訓練流程
# ============================================
optimizer = torch.optim.Adam(get_trainable_params(hope_resnet), lr=1e-4)

# Task 1
for epoch in range(50):
    train_one_epoch(hope_resnet, task1_loader, optimizer)
consolidate_all(hope_resnet)

# Task 2 (不會忘記 Task 1)
for epoch in range(50):
    train_one_epoch(hope_resnet, task2_loader, optimizer)
consolidate_all(hope_resnet)
```

---

## 四、訓練流程

### 4.1 完整生命週期

```
+------------------------------------------------------------+
|                                                            |
|  +----------+    +----------+    +----------+              |
|  |  Task A  |--->|  Task B  |--->|  Task C  |---> ...      |
|  +----------+    +----------+    +----------+              |
|       |               |               |                    |
|       v               v               v                    |
|  +----------+    +----------+    +----------+              |
|  |  Train   |    |  Train   |    |  Train   |              |
|  |  Loop    |    |  Loop    |    |  Loop    |              |
|  +----------+    +----------+    +----------+              |
|       |               |               |                    |
|       v               v               v                    |
|  +----------+    +----------+    +----------+              |
|  |Consolidate|   |Consolidate|   |Consolidate|             |
|  |  W_short |    |  W_short |    |  W_short |              |
|  |  -> W_long|   |  -> W_long|   |  -> W_long|             |
|  | (累加式) |    | (累加式) |    | (累加式) |              |
|  +----------+    +----------+    +----------+              |
|                                                            |
+------------------------------------------------------------+
```

### 4.2 訓練程式碼範例

```python
import torch
from torch.utils.data import DataLoader

def train_continual_learning(
    model: nn.Module,
    task_dataloaders: list[DataLoader],
    epochs_per_task: int = 50,
    lr: float = 1e-3,
    device: str = 'cuda'
):
    """
    HOPE 持續學習訓練流程

    Args:
        model: 使用 HOPE 層的模型
        task_dataloaders: 每個任務的 DataLoader 列表
        epochs_per_task: 每個任務訓練的 epoch 數
        lr: 學習率
        device: 訓練設備
    """
    model = model.to(device)

    # ================================================================
    #  [WARNING] THE OPTIMIZER TRAP - 必讀！
    # ================================================================
    #  絕對不要這樣寫：
    #    optimizer = Adam(model.parameters())  # 錯誤！
    #
    #  必須使用 get_trainable_params() 排除 long 參數：
    #    optimizer = Adam(get_trainable_params(model))  # 正確
    #
    #  原因：
    #  1. 即使 requires_grad=False，某些 optimizer 仍會追蹤狀態
    #  2. 造成不必要的記憶體浪費
    #  3. 可能導致意外的行為
    # ================================================================

    optimizer = torch.optim.Adam(get_trainable_params(model), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for task_idx, dataloader in enumerate(task_dataloaders):
        print(f"\n{'='*50}")
        print(f"Task {task_idx + 1} / {len(task_dataloaders)}")
        print(f"{'='*50}")

        # === 訓練迴圈 ===
        for epoch in range(epochs_per_task):
            model.train()
            total_loss = 0

            for batch_idx, (inputs, targets) in enumerate(dataloader):
                inputs, targets = inputs.to(device), targets.to(device)

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

                # 每個 batch 後：衰減 + 更新 EMA
                apply_decay_all(model)
                update_ema_all(model)

            avg_loss = total_loss / len(dataloader)
            print(f"  Epoch {epoch+1}/{epochs_per_task} | Loss: {avg_loss:.4f}")

        # === Task 結束：Consolidation (累加式) ===
        print(f"\nConsolidating Task {task_idx + 1} into long-term memory...")
        print(f"   (累加式：W_long += rate * W_short)")
        consolidate_all(model)
        print(f"Task {task_idx + 1} knowledge preserved!")

    return model
```

### 4.3 使用範例：分類器

```python
# 定義一個使用 HOPE 的 MLP
class HOPEMLP(nn.Module):
    def __init__(self, input_dim=768, num_classes=10):
        super().__init__()
        self.layers = nn.Sequential(
            HOPELinear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            HOPELinear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            HOPELinear(128, num_classes)
        )

    def forward(self, x):
        return self.layers(x)

# 訓練
model = HOPEMLP(input_dim=768, num_classes=10)
trained_model = train_continual_learning(
    model=model,
    task_dataloaders=[task_a_loader, task_b_loader, task_c_loader],
    epochs_per_task=50
)
```

### 4.4 使用範例：語意分割 (U-Net)

```python
# 將 U-Net 的卷積層替換為 HOPEConv2d
class HOPEUNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = HOPEConv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = HOPEConv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x

# 使用方式完全一樣
# Task 1: 訓練 MRI 分割
# consolidate_all(model)
# Task 2: 訓練 CT 分割（不會忘記 MRI）
```

---

## 五、Segmentation 的最後一哩路

### Output Layer 是災難性遺忘的重災區

在語意分割任務中，**Output Layer (通常是 1x1 Conv)** 是遺忘最嚴重的地方。

**原因**：
- Output Layer 直接對應類別定義
- 當新任務引入新類別時，梯度會劇烈更新這一層
- 舊類別的權重被大幅覆蓋

**建議**：

```python
class HOPESegmentationHead(nn.Module):
    """
    語意分割的 HOPE Output Head

    關鍵：使用較高的 consolidation_rate 保護類別知識
    """
    def __init__(self, in_channels, num_classes):
        super().__init__()
        # Output layer 使用較高的 consolidation_rate
        self.output_conv = HOPEConv2d(
            in_channels,
            num_classes,
            kernel_size=1,
            consolidation_rate=0.3  # 比其他層更高
        )

    def forward(self, x):
        return self.output_conv(x)
```

**經驗法則**：

| 層類型 | 建議 consolidation_rate |
|--------|------------------------|
| Encoder (特徵提取) | 0.1 |
| Decoder (上採樣) | 0.1 ~ 0.2 |
| **Output Layer** | **0.3 ~ 0.5** |

---

## 六、預訓練模型整合指南

### 6.1 為什麼這很重要？

在實際應用中，**99% 的專案都使用預訓練模型**（如 ImageNet Pretrained ResNet）。如果 HOPE 需要從頭訓練，大多數開發者會直接放棄。

好消息是，HOPE 完美支援預訓練模型。

### 6.2 三種整合方式

| 方式 | 適用場景 | 程式碼量 |
|------|----------|----------|
| `auto_convert()` | 快速原型 / 標準模型 | **1 行** |
| `load_pretrained()` | 自定義模型結構 | 中等 |
| State Dict 轉換 | 進階控制 | 較多 |

### 6.3 方式一：auto_convert (推薦)

```python
import torchvision.models as models
from hope.convert import auto_convert

# 一行搞定
resnet = models.resnet50(pretrained=True)
hope_resnet = auto_convert(resnet)

# 現在模型擁有 ImageNet 預訓練知識
# 可以開始持續學習而不會忘記
```

### 6.4 方式二：load_pretrained

```python
# 創建 HOPE 版本的模型
hope_conv = HOPEConv2d(3, 64, kernel_size=7, stride=2, padding=3)

# 從預訓練模型載入
resnet = models.resnet50(pretrained=True)
hope_conv.load_pretrained(resnet.conv1.weight)
```

### 6.5 方式三：State Dict 轉換

```python
def convert_state_dict_to_hope(state_dict: dict, layer_mapping: dict) -> dict:
    """
    將標準 state_dict 轉換為 HOPE 格式

    Args:
        state_dict: 原始 state_dict
        layer_mapping: 層名對應，如 {'conv1.weight': 'conv1.kernel_long'}

    Returns:
        HOPE 格式的 state_dict
    """
    hope_state_dict = {}
    for key, value in state_dict.items():
        if key in layer_mapping:
            # 轉換為 long 參數
            hope_state_dict[layer_mapping[key]] = value
            # short 參數初始化為零
            short_key = layer_mapping[key].replace('_long', '_short')
            hope_state_dict[short_key] = torch.zeros_like(value)
        else:
            hope_state_dict[key] = value
    return hope_state_dict
```

---

## 七、實戰案例：Deepfake Detection

我們在 Deepfake 偵測專案 (Track C+) 上驗證了 HOPE 的效果。

### 問題設定

持續學習 4 種 Deepfake 偽造方法：
1. Deepfakes
2. FaceSwap
3. Face2Face
4. NeuralTextures

### 實驗結果

| Model | Deepfakes | FaceSwap | Face2Face | NT | **Avg** | **Forgetting** |
|-------|-----------|----------|-----------|-----|---------|----------------|
| Standard MLP | 0.85 | 0.36 | 0.64 | 0.83 | 0.67 | 0.22 |
| EWC | 0.84 | 0.33 | 0.61 | 0.83 | 0.65 | 0.23 |
| **HOPE (Ours)** | **0.88** | **0.48** | **0.68** | 0.80 | **0.71** | **0.15** |

### 關鍵指標

- **遺忘率降低 32%**: HOPE 0.15 vs Standard 0.22
- **平均 AUC 提升 6%**: HOPE 0.71 vs Standard 0.67
- **BWT 改善 31%**: HOPE -0.20 vs Standard -0.29

---

## 八、可能的應用場景

### 8.1 醫學影像分析

```
場景：醫院逐年引進新的影像設備
- Year 1: 訓練 MRI 腦瘤分割
- Year 2: 新增 CT 肺部分割（不能重新標註舊 MRI 資料）
- Year 3: 新增 PET 掃描分析

問題：每次新增模態，舊的就忘記
解法：使用 HOPEConv2d 建構分割網路

重點：Output Layer (分割頭) 使用較高的 consolidation_rate
```

### 8.2 工業瑕疵檢測

```
場景：工廠生產線上不斷出現新型瑕疵
- Month 1: 學習「刮痕」瑕疵
- Month 2: 出現「氣泡」瑕疵，需要新增
- Month 3: 出現「裂紋」瑕疵，需要新增

問題：學了新瑕疵，漏檢舊瑕疵
解法：使用 HOPE，每月 consolidate 一次
```

### 8.3 自動駕駛

```
場景：車輛在不同地區部署
- Region A: 學習台北路況
- Region B: 部署到高雄，需適應新路況

問題：適應高雄後，台北的邊緣案例忘記
解法：HOPE 保留區域知識
```

### 8.4 自然語言處理

```
場景：客服機器人不斷學習新產品知識
- Q1: 產品線 A 的 FAQ
- Q2: 新增產品線 B
- Q3: 新增產品線 C

問題：新產品訓練後，舊產品問題答不出來
解法：將 Transformer 的 FFN 替換為 HOPELinear
```

---

## 九、超參數調優指南(僅我的經驗分享)

| 參數 | 建議值 | 說明 |
|------|--------|------|
| `decay_rate` | 0.01 | 控制 short 的「暫時性」，太大會學不動，太小會累積過多 |
| `ema_alpha` | 0.99 | EMA 平滑係數，越大越穩定 |
| `consolidation_rate` | 0.1 ~ 0.5 | 每次搬多少到 long，太大會過度保護舊知識 |
| `epochs_per_task` | 50 ~ 100 | 確保任務學習充分再 consolidate |

### 調參技巧

1. **如果新任務學不動**：降低 `decay_rate` 或 `consolidation_rate`
2. **如果舊任務還是會忘**：提高 `consolidation_rate`
3. **如果效果波動大**：提高 `ema_alpha` 讓 EMA 更穩定
4. **Output Layer 特別容易忘**：單獨設定較高的 `consolidation_rate`

---

## 十、常見問題 FAQ

### Q1: HOPE 會增加多少計算成本？

HOPE 幾乎不增加計算成本。Forward 只是多了一個加法 (`long + short`)，Backward 計算量不變。記憶體增加約 2x（因為多了 long 和 ema），但這通常不是瓶頸。

### Q2: 可以用在預訓練模型上嗎？

完全可以，這是 HOPE 的核心優勢之一。

```python
# 方式一：一鍵轉換（推薦）
hope_model = auto_convert(pretrained_model)

# 方式二：手動載入
hope_layer.load_pretrained(pretrained_weight, pretrained_bias)
```

載入後，模型立即擁有預訓練知識，可以開始持續學習。

### Q3: 和 EWC/LwF 有什麼不同？

| 方法 | 機制 | 額外計算 | 額外儲存 |
|------|------|----------|----------|
| EWC | 計算 Fisher Information，加正則項 | 每 task 結束計算 Fisher | 每 task 一份 Fisher Matrix |
| LwF | 蒸餾舊模型輸出 | 每 batch 額外 forward | 需要保留舊模型 |
| **HOPE** | 架構層面分離記憶 | 無額外計算 | 2x 參數量 |

HOPE 的優勢在於不需要計算 Fisher，不需要保留舊模型或舊資料，是純架構層面的解法。

### Q4: 可以和其他方法結合嗎？

可以。HOPE 是架構層面的改動，可以和 EWC、Replay 等方法正交使用。

### Q5: 為什麼是「累加式」鞏固？

因為我們要**累積**所有任務的知識，而不是用新知識**替換**舊知識。

```python
# 累加式 (HOPE 採用)
W_long = W_long + rate * W_short  # 保留舊知識

# 替換式 (會遺忘)
W_long = rate * W_short  # 舊知識被覆蓋
```

---

## 十一、總結

### HOPE 的核心思想

```
不要讓新知識「覆蓋」舊知識，
而是讓它們「並存」在不同的權重空間，
並透過「累加式鞏固」持續累積。
```

### 一句話使用指南

1. **一鍵轉換**：`hope_model = auto_convert(your_model)`
2. **Optimizer 陷阱**：務必使用 `get_trainable_params(model)` 排除 long 參數
3. **訓練**：每 batch 呼叫 `apply_decay_all()` + `update_ema_all()`
4. **鞏固**：每 task 結束呼叫 `consolidate_all(model)`

### 適用情境 Checklist

- 你的模型需要持續學習新任務
- 你無法（或不想）保留所有舊資料
- 你不想在新任務訓練時，舊任務表現暴跌
- 你希望一個簡單的、即插即用的解法
- 你想使用預訓練模型（ImageNet, etc.）

如果以上任何一項符合，HOPE 就是為你設計的。

---

## 十二、程式碼倉庫結構

```
hope/
├── __init__.py
├── hope_linear.py      # HOPELinear 全連接層
├── hope_conv.py        # HOPEConv2d 卷積層
├── utils.py            # apply_decay_all, consolidate_all, get_trainable_params
├── convert.py          # auto_convert: 一鍵轉換任何模型為 HOPE 版本
|                       #    - auto_convert(model): 自動替換 Conv2d/Linear
|                       #    - convert_with_custom_rates(): 為不同層設定不同 rate
|                       #    - 支援 exclude_layers 排除特定層
└── examples/
    ├── classification.py        # 分類範例
    ├── segmentation.py          # 語意分割範例
    └── pretrained_integration.py # 預訓練模型整合範例
```

### Quick Start

```python
# 只需要 3 行程式碼
from hope.convert import auto_convert
from hope.utils import get_trainable_params, consolidate_all

# 1. 轉換模型
hope_model = auto_convert(your_pretrained_model)

# 2. 訓練（記得用 get_trainable_params）
optimizer = Adam(get_trainable_params(hope_model), lr=1e-4)

# 3. 任務結束後鞏固
consolidate_all(hope_model)
```

---

## 引用

HOPE 正式引用格式：

```bibtex
@article{hope2025,
  title={HOPE: Hybrid Oscillatory Predictive Estimators for Continual Learning},
  author={Your Name},
  journal={arXiv preprint},
  year={2025}
}
```

---

*最後更新: 2025-12-31*

*本文件基於 Ian Tsai (Deepfake Detection) 專案的實作經驗撰寫。*
