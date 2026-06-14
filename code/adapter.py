import torch
import torch.nn as nn
import math
from .hilo import HiLo


class StandardAdapter(nn.Module):
    """
    标准的 Houlsby 架构 Adapter (基准对比)。
    结构: Down -> Act -> Up
    """

    def __init__(self, in_dim: int, bottleneck_dim: int = 64, act_layer=nn.GELU):
        super().__init__()
        self.down = nn.Linear(in_dim, bottleneck_dim)
        self.act = act_layer()
        self.up = nn.Linear(bottleneck_dim, in_dim)

        # 零初始化 Up 投影，保证初始状态为恒等映射
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 残差连接通常在 Adapter 外部或内部均可，这里采用内部残差
        residual = x
        x = self.down(x)
        x = self.act(x)
        x = self.up(x)
        return residual + x


class HiLoAdapter(nn.Module):
    """
    HiLo-Adapter: 频率感知的高效微调模块。

    该模块解决了 ViT 微调中的高频过拟合问题。
    它被插入到 Transformer 层中，利用 HiLo Attention 替代全连接层，
    显式地分离高频细节和低频结构。
    """

    def __init__(self, in_dim: int, bottleneck_dim: int = 64,
                 num_heads: int = 4, window_size: int = 2, alpha: float = 0.5):
        super().__init__()

        # 1. 降维投影
        self.down_proj = nn.Linear(in_dim, bottleneck_dim)
        self.act = nn.GELU()

        # 2. 核心频率解耦模块 (在瓶颈层维度上操作)
        self.hilo_attn = HiLo(
            dim=bottleneck_dim,
            num_heads=num_heads,
            window_size=window_size,
            alpha=alpha
        )

        # 3. 升维投影
        self.up_proj = nn.Linear(bottleneck_dim, in_dim)

        # 4. 零初始化 (Zero-Init)
        # 这是 PEFT 方法收敛的关键：初始化时 Adapter 输出应为 0，
        # 确保模型以预训练状态开始。
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): 输入特征 (B, N, C)
        """
        residual = x

        # 1. 降维
        x_down = self.down_proj(x)  # (B, N, d)
        x_down = self.act(x_down)

        # 2. 空间结构识别与令牌分离
        B, N, C_down = x_down.shape

        # 尝试推断 H, W
        h_pure = int(math.sqrt(N))
        has_cls = False

        if h_pure * h_pure == N:
            # 无 CLS, 纯空间特征
            H, W = h_pure, h_pure
            x_spatial = x_down
            cls_token = None
        else:
            h_cls = int(math.sqrt(N - 1))
            if h_cls * h_cls == N - 1:
                # 含 CLS
                has_cls = True
                H, W = h_cls, h_cls
                cls_token = x_down[:, 0:1, :]  # (B, 1, d)
                x_spatial = x_down[:, 1:, :]  # (B, H*W, d)
            else:
                # 异常处理：无法解析空间结构
                raise ValueError(f"Sequence length {N} is incompatible with square grid logic.")

        # 3. 通过 HiLo 处理空间特征
        # HiLo 内部会进行 2D reshape, window partition, FFT-like splitting 等操作
        x_spatial_out = self.hilo_attn(x_spatial, H, W)

        # 4. 令牌重组
        if has_cls:
            # CLS 令牌绕过 HiLo 模块 (或可视需求添加单独的 MLP 处理)
            # 这里保持最简设计：Identity Pass
            x_combined = torch.cat([cls_token, x_spatial_out], dim=1)
        else:
            x_combined = x_spatial_out

        # 5. 升维与残差连接
        x_out = self.up_proj(x_combined)

        return residual + x_out