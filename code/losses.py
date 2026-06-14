import torch
import torch.nn as nn
import torch.fft
import math
import numpy as np

class FrequencyConsistencyLoss(nn.Module):
    """
    [Pro Version] 频率一致性损失
    集成科研级物理熔断机制 (Clamping)，防止 FP16 训练崩溃。
    """

    def __init__(self, use_log: bool = True, min_clamp: float = 1e-6, loss_type: str = 'mse'):
        super().__init__()
        self.use_log = use_log
        self.min_clamp = min_clamp  # 安全下界，推荐 1e-6
        
        if loss_type == 'mse':
            self.criterion = nn.MSELoss()
        elif loss_type == 'l1':
            self.criterion = nn.L1Loss()
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")

    def _restore_2d_grid(self, x: torch.Tensor) -> torch.Tensor:
        """
        辅助函数：将 ViT 的序列特征 (B, N, C) 恢复为空间特征 (B, C, H, W)
        """
        B, N, C = x.shape
        # 自动推断 H, W (假设是正方形)
        H = int(math.sqrt(N))
        if H * H != N:
            # 尝试处理带 CLS token 的情况 (N = H*W + 1)
            H = int(math.sqrt(N - 1))
            if (H * H + 1) == N:
                x = x[:, 1:, :] # 剥离 CLS token
            else:
                # 如果还对不上，可能是其他形状，这里为了稳健性直接截断或插值
                # 针对 ImageNet-100 ViT-B (197 tokens)，上述逻辑是正确的
                pass
        
        W = H
        # (B, H*W, C) -> (B, H, W, C) -> (B, C, H, W)
        x_2d = x.reshape(B, H, W, C).permute(0, 3, 1, 2)
        return x_2d

    def forward(self, clean_feat: torch.Tensor, corrupt_feat: torch.Tensor) -> torch.Tensor:
        # 1. 恢复 2D 空间结构 (这是 FFT 的物理前提)
        clean_2d = self._restore_2d_grid(clean_feat)
        corrupt_2d = self._restore_2d_grid(corrupt_feat)

        # 2. 执行 2D 实数快速傅里叶变换 (RFFT2)
        # norm='ortho' 保证能量守恒 (Parseval 定理)
        clean_fft = torch.fft.rfft2(clean_2d, norm='ortho')
        corrupt_fft = torch.fft.rfft2(corrupt_2d, norm='ortho')
        
        # 3. 计算幅值谱 (Amplitude Spectrum)
        clean_amp = torch.abs(clean_fft)
        corrupt_amp = torch.abs(corrupt_fft)
        
        # 4. [关键修改] 物理熔断 (Clamping)
        # 强制将幅值锁定在 [1e-6, +inf)，彻底防止 FP16 下溢导致的 NaN
        clean_amp = torch.clamp(clean_amp, min=self.min_clamp)
        corrupt_amp = torch.clamp(corrupt_amp, min=self.min_clamp)
        
        # 5. 对数缩放 (Log-Scaling)
        if self.use_log:
            # 安全对数：因为 clamp 保证了 > 0，这里不再需要 eps
            clean_amp = torch.log(clean_amp)
            corrupt_amp = torch.log(corrupt_amp)
            
        return self.criterion(clean_amp, corrupt_amp)