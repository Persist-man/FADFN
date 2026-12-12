import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 卷积化 Haar 小波变换
# ============================================================
class HaarDWTFast(nn.Module):
    """用深度可分离卷积实现 Haar 分解（懒注册 buffer，兼容旧 checkpoint）"""

    def __init__(self, channels=None):
        super().__init__()
        # 不再强制在 __init__ 里 register_buffer，
        # 因为旧 .pt 反序列化时不会走 __init__。
        if channels is not None:
            self.register_buffer(
                'weight', self._make_weight(channels, torch.float32)
            )

    @staticmethod
    def _make_weight(C, dtype):
        """构造 [4C, 1, 2, 2] 的分组卷积核：[LL, LH, HL, HH] per channel"""
        ll = torch.tensor([[ 1.,  1.], [ 1.,  1.]], dtype=dtype) / 2
        lh = torch.tensor([[ 1.,  1.], [-1., -1.]], dtype=dtype) / 2
        hl = torch.tensor([[ 1., -1.], [ 1., -1.]], dtype=dtype) / 2
        hh = torch.tensor([[ 1., -1.], [-1.,  1.]], dtype=dtype) / 2
        w = torch.stack([ll, lh, hl, hh], dim=0).view(4, 1, 2, 2)
        return w.repeat(C, 1, 1, 1)   # [4C, 1, 2, 2]

    def forward(self, x):
        B, C, H, W = x.shape
        assert H % 2 == 0 and W % 2 == 0, "Haar 需要偶数尺寸输入"

        # ---- 懒加载：buffer 永远保持 FP32，避免污染 state_dict / EMA ----
        w = self._buffers.get('weight', None)
        if (w is None
                or w.numel() == 0
                or w.shape[0] != 4 * C
                or w.device != x.device
                or w.dtype != torch.float32):  # ← 只强制 FP32
            w = self._make_weight(C, torch.float32).to(x.device)
            self.register_buffer('weight', w)  # ← 永远是 fp32

        # 显式对齐 dtype 后再卷积：autocast 下 x 可能是 fp16，
        # 这里只是临时转换，不会改变 buffer 本身的 dtype
        out = F.conv2d(x, w.to(x.dtype), stride=2, groups=C)
        out = out.view(B, C, 4, H // 2, W // 2)
        return out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]


class HaarIWTFast(nn.Module):
    """用逐元素操作实现 Haar 逆变换"""
    def forward(self, ll, lh, hl, hh):
        B, C, H, W = ll.shape
        a = (ll + lh + hl + hh) * 0.5
        b = (ll + lh - hl - hh) * 0.5
        c = (ll - lh + hl - hh) * 0.5
        d = (ll - lh - hl + hh) * 0.5
        out = torch.stack([a, b, c, d], dim=-1)       # [B, C, H, W, 4]
        out = out.view(B, C, H, W, 2, 2)
        out = out.permute(0, 1, 2, 4, 3, 5)           # [B, C, H, 2, W, 2]
        return out.reshape(B, C, 2 * H, 2 * W)


# ============================================================
# 频率门控（保持不变）
# ============================================================
class FrequencyGate(nn.Module):
    """动态频率选择门控：首次前向时按真实通道数构建 MLP"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channels = channels
        self.reduction = reduction
        self.mlp = None
        self._cached_dim = None

    def _build(self, in_dim, device):
        hidden = max(in_dim // self.reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 4),
        ).to(device)
        self._cached_dim = in_dim

    def forward(self, subbands):
        B, C = subbands[0].shape[:2]
        in_dim = C * 4

        if self.mlp is None or self._cached_dim != in_dim:
            self._build(in_dim, subbands[0].device)

        desc = torch.cat(
            [F.adaptive_avg_pool2d(sb, 1).view(B, C) for sb in subbands],
            dim=1
        )  # [B, 4C]

        # 按子带做 L2 归一化，消除 LL/HH 的量级差异
        desc = desc.view(B, 4, C)
        desc = F.normalize(desc, p=2, dim=2, eps=1e-4).view(B, 4 * C)

        logits = self.mlp(desc)
        return F.softmax(logits, dim=1)


# ============================================================
# FADFN（卷积化 Haar 版本）
# ============================================================
class FADFN(nn.Module):
    def __init__(self, c_low, c_high, c_out=None):
        super().__init__()
        c_out = c_out or c_low
        # 卷积化的 Haar（无需 autocast 强制 FP32）
        self.dwt = HaarDWTFast(c_low)
        self.iwt = HaarIWTFast()
        self.gate = FrequencyGate(c_low)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(c_low + c_high, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )
        self.last_gate_weights = None

    def forward(self, x):
        f_low, f_high = x

        # 通道少的作为低层细节（走 DWT）
        if f_low.shape[1] > f_high.shape[1]:
            f_low, f_high = f_high, f_low

        B, C_low, H, W = f_low.shape
        # 奇数尺寸对齐（Haar 需偶数）
        if H % 2 != 0 or W % 2 != 0:
            f_low = F.pad(f_low, (0, W % 2, 0, H % 2), mode='replicate')
            H, W = f_low.shape[2:]
#原来代码
        # ---- DWT 分解（卷积实现，自动适配 autocast） ----
        # ll, lh, hl, hh = self.dwt(f_low)
#原来
        #以下是替换的
        # ---- DWT 分解（兼容 pytorch_wavelets.DWTForward 与自定义 HaarDWTFast） ----
        dwt_out = self.dwt(f_low)

        if isinstance(dwt_out, (tuple, list)) and len(dwt_out) == 2:
            # pytorch_wavelets.DWTForward: (ll, yh)，yh 为 list，yh[0] 形状 [B,C,3,H,W]
            ll, yh = dwt_out
            high = yh[0] if isinstance(yh, (tuple, list)) else yh
            if torch.is_tensor(high) and high.dim() == 5:
                lh, hl, hh = high.unbind(dim=2)  # 拆成 3 个 [B,C,H,W]
            elif torch.is_tensor(high) and high.dim() == 4 and high.shape[1] == 3:
                lh, hl, hh = high.unbind(dim=1)
            else:
                raise RuntimeError(f"Unexpected DWT high-freq shape: {tuple(high.shape)}")
        elif isinstance(dwt_out, (tuple, list)) and len(dwt_out) == 4:
            # 自定义 HaarDWTFast: (LL, LH, HL, HH)
            ll, lh, hl, hh = dwt_out
        elif torch.is_tensor(dwt_out) and dwt_out.dim() == 4 and dwt_out.shape[1] == 4:
            # 单 tensor 4 通道: 按通道切
            ll, lh, hl, hh = torch.chunk(dwt_out, 4, dim=1)
        else:
            raise RuntimeError(
                f"Unexpected DWT output: type={type(dwt_out).__name__}, "
                f"len={len(dwt_out) if hasattr(dwt_out, '__len__') else 'N/A'}"
            )
#替换的部分

        # ---- 门控 ----
        weights = self.gate([ll, lh, hl, hh])     # [B, 4]

        # ---- 每个子带独立加权 ----
        w_ll = weights[:, 0].view(B, 1, 1, 1)
        w_lh = weights[:, 1].view(B, 1, 1, 1)
        w_hl = weights[:, 2].view(B, 1, 1, 1)
        w_hh = weights[:, 3].view(B, 1, 1, 1)

        gated_ll = w_ll * ll
        gated_lh = w_lh * lh
        gated_hl = w_hl * hl
        gated_hh = w_hh * hh

        # ---- IWT 重建 ----
        # f_recon = self.iwt(gated_ll, gated_lh, gated_hl, gated_hh)

        # ---- IWT 重建（兼容 pytorch_wavelets.DWTInverse 与自定义 HaarIWTFast） ----
        iwt = self.iwt
        if 'DWTInverse' in type(iwt).__name__ or hasattr(iwt, 'wave'):
            # pytorch_wavelets.DWTInverse: forward(coeffs)，coeffs=(yl, yh)，
            # yh 为 list，元素形状 [B, C, 3, H', W']，dim=2 顺序必须与 dwt 返回时一致
            high = torch.stack([gated_lh, gated_hl, gated_hh], dim=2)  # [B,C,3,H',W']
            f_recon = iwt((gated_ll, [high]))
        else:
            # 自定义 HaarIWTFast: forward(ll, lh, hl, hh)
            f_recon = iwt(gated_ll, gated_lh, gated_hl, gated_hh)




        # ---- 残差（让门控学修正量） ----
        f_recon = f_recon + f_low.to(f_recon.dtype)

        # ---- 与高层特征融合 ----
        f_high_up = F.interpolate(
            f_high, size=f_recon.shape[2:],
            mode='bilinear', align_corners=False
        )
        # autocast 下 f_high_up 与 f_recon 可能精度不同，对齐
        f_high_up = f_high_up.to(f_recon.dtype)

        f_concat = torch.cat([f_recon, f_high_up], dim=1)
        out = self.fusion_conv(f_concat)

        self.last_gate_weights = weights.detach()
        return out