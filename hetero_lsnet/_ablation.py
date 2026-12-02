import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class FastCILinear(nn.Module):
    """Channel-independent low-rank matrix: W_c = U_c V_c; configurable r."""
    def __init__(self, channels, seq_len, pred_len, rank=64):
        super().__init__()
        self.rank = min(rank, seq_len, pred_len)
        self.u = nn.Parameter(torch.empty(channels, seq_len, self.rank))
        self.v = nn.Parameter(torch.empty(channels, self.rank, pred_len))
        self.bias = nn.Parameter(torch.zeros(channels, pred_len))
        nn.init.normal_(self.u, 0.0, 1.0 / math.sqrt(seq_len))
        nn.init.normal_(self.v, 0.0, 1.0 / math.sqrt(self.rank))
    def forward(self, x):
        xc = x.permute(1,0,2).contiguous()
        mid = torch.bmm(xc, self.u)
        pred = torch.bmm(mid, self.v)
        return (pred + self.bias.unsqueeze(1).to(pred.dtype)).permute(1,0,2)


class AdaptiveGaussianTrend(nn.Module):
    """
    通道独立自适应高斯趋势解耦模块
    实现时频最优局部化，引入 3-sigma 截断约束与局部平滑动量外推。
    """

    def __init__(self, channels, max_kernel_size=25):
        super(AdaptiveGaussianTrend, self).__init__()
        self.kernel_size = max_kernel_size if max_kernel_size % 2 == 1 else max_kernel_size + 1
        self.pad_len = self.kernel_size // 2

        grid = torch.arange(-self.pad_len, self.pad_len + 1, dtype=torch.float32)
        self.register_buffer('grid_squared', grid ** 2)

        self.sigma_params = nn.Parameter(torch.ones(channels, 1, 1) * 2.0)
        self.sigma_upper_bound = self.pad_len / 3.0

    def forward(self, x):
        B, C, L = x.shape
        # 方差严格约束，从数学上杜绝边缘截断误差
        sigma_sq = (torch.sigmoid(self.sigma_params) * self.sigma_upper_bound + 1e-3) ** 2

        gaussian_weights = torch.exp(-self.grid_squared.view(1, 1, -1) / (2 * sigma_sq))
        gaussian_weights = gaussian_weights / gaussian_weights.sum(dim=-1, keepdim=True)

        # 局部平滑一阶动量外推 (3步平均斜率，防止边界高频尖峰引起杠杆爆炸)
        safe_step = min(3, L - 1)

        delta_left = (x[:, :, safe_step:safe_step + 1] - x[:, :, 0:1]) / float(safe_step)
        steps_left = torch.arange(self.pad_len, 0, -1, device=x.device).view(1, 1, -1)
        pad_left = x[:, :, 0:1] - delta_left * steps_left

        delta_right = (x[:, :, -1:] - x[:, :, -(safe_step + 1):-safe_step]) / float(safe_step)
        steps_right = torch.arange(1, self.pad_len + 1, device=x.device).view(1, 1, -1)
        pad_right = x[:, :, -1:] + delta_right * steps_right

        x_pad = torch.cat([pad_left, x, pad_right], dim=-1)
        return F.conv1d(x_pad, gaussian_weights, groups=C)


class HamacherSpectralGate(nn.Module):
    """
    Hamacher型可学习频域门控。带eps的式子不满足严格t-范数单位元和proper nullnorm公理。
    """

    def __init__(self, channels, seq_len, beta=0.5, learnable_beta=True, gate_init=0.05, learnable_gate=True):
        super(HamacherSpectralGate, self).__init__()
        self.freq_len = seq_len // 2 + 1

        self.energy_proj = nn.Parameter(torch.ones(1, channels, self.freq_len))
        self.energy_bias = nn.Parameter(torch.zeros(1, channels, self.freq_len))

        self.e = nn.Parameter(torch.ones(1, channels, 1) * 0.4)
        self.a = nn.Parameter(torch.ones(1, channels, 1) * 0.8)
        self.alpha = nn.Parameter(torch.ones(1, channels, 1) * 0.2)
        beta = float(max(1e-4, min(1.0 - 1e-4, beta)))
        beta_logit = math.log(beta / (1.0 - beta))
        if learnable_beta:
            self.beta_logit = nn.Parameter(torch.ones(1, channels, 1) * beta_logit)
        else:
            self.register_buffer('beta_logit', torch.ones(1, channels, 1) * beta_logit)

        gate_init = float(max(1e-4, min(1.0 - 1e-4, gate_init)))
        gate_logit = math.log(gate_init / (1.0 - gate_init))
        if learnable_gate:
            self.gate_logit = nn.Parameter(torch.ones(1, channels, 1) * gate_logit)
        else:
            self.register_buffer('gate_logit', torch.ones(1, channels, 1) * gate_logit)

        nn.init.normal_(self.energy_proj, mean=1.0, std=0.02)

    def forward(self, residual):
        orig_dtype = residual.dtype
        residual_fp32 = residual.to(torch.float32)

        res_freq = torch.fft.rfft(residual_fp32, dim=-1)
        amp = torch.abs(res_freq)
        norm_amp = amp / (amp.max(dim=-1, keepdim=True)[0] + 1e-5)

        state_R = torch.sigmoid(norm_amp * self.energy_proj.to(torch.float32) + self.energy_bias.to(torch.float32))

        e_s = torch.sigmoid(self.e).to(torch.float32)
        a_s = torch.sigmoid(self.a).to(torch.float32)
        x = state_R
        y = torch.sigmoid(self.alpha).to(torch.float32)

        # 连续松弛的非线性抑制分母，加入 eps 防止数值断链
        eps = 1e-7
        num = x * y
        den = e_s + (1 - e_s) * (x + y - x * y) + eps
        res = num / den

        # S09 exact real-number algebraic rewrite; threshold response remains present.
        # For any res,a_s in [0,1]: original piecewise expression = res-a_s*ReLU(res-a_s).
        confidence_mask = res - a_s * F.relu(res - a_s)

        # Algebraically consolidated effective gate; preserves the learned parameters.
        beta = torch.sigmoid(self.beta_logit).to(torch.float32)
        gate = torch.sigmoid(self.gate_logit).to(torch.float32)
        effective_mask = 1.0 - (gate * beta) * (1.0 - confidence_mask)
        residual_clean = torch.fft.irfft(res_freq * effective_mask, n=residual_fp32.size(-1), dim=-1)
        return residual_clean.to(orig_dtype)


class RevIN(nn.Module):
    """可逆实例归一化"""

    def __init__(self, num_features, eps=1e-5):
        super(RevIN, self).__init__()
        self.eps = eps
        self.affine_weight = nn.Parameter(torch.ones(1, num_features, 1))
        self.affine_bias = nn.Parameter(torch.zeros(1, num_features, 1))

    def forward(self, x, mode):
        if mode == 'norm':
            self.mean = torch.mean(x, dim=2, keepdim=True).detach()
            self.stdev = torch.sqrt(torch.var(x, dim=2, keepdim=True, unbiased=False) + self.eps).detach()
            return ((x - self.mean) / self.stdev) * self.affine_weight + self.affine_bias
        elif mode == 'denorm':
            return ((x - self.affine_bias) / self.affine_weight) * self.stdev + self.mean


class Model(nn.Module):
    """Hetero-LSNet"""

    VARIANT_ALIASES = {
        'Hetero_LSNet': 'Full Model',
        'Full Model': 'Full Model',
        'Full_Model': 'Full Model',
        'full_model': 'Full Model',
        'Hetero_LSNet_wo_Hetero': 'w/o All Modules',
        'Hetero_LSNet_wo_All_Modules': 'w/o All Modules',
        'w/o All Modules': 'w/o All Modules',
        'wo_All_Modules': 'w/o All Modules',
        'wo_all_modules': 'w/o All Modules',
        'Hetero_LSNet_wo_Nullnorm': 'w/o Freq Filter',
        'Hetero_LSNet_wo_Freq_Filter': 'w/o Freq Filter',
        'w/o Freq Filter': 'w/o Freq Filter',
        'wo_Freq_Filter': 'w/o Freq Filter',
        'wo_freq_filter': 'w/o Freq Filter',
        'Hetero_LSNet_wo_Gaussian': 'w/o Gaussian Kernel',
        'Hetero_LSNet_wo_Gaussian_Kernel': 'w/o Gaussian Kernel',
        'w/o Gaussian Kernel': 'w/o Gaussian Kernel',
        'wo_Gaussian_Kernel': 'w/o Gaussian Kernel',
        'wo_gaussian_kernel': 'w/o Gaussian Kernel',
        'w/o Adaptive Gaussian Trend': 'w/o Gaussian Kernel',
        'wo_Adaptive_Gaussian_Trend': 'w/o Gaussian Kernel',
    }

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.return_residual = bool(getattr(configs, 'return_residual', False))
        self.model_name = getattr(configs, 'model', 'Hetero_LSNet')
        raw_variant = getattr(configs, 'ablation_variant', self.model_name)
        self.ablation_variant = self.VARIANT_ALIASES.get(raw_variant, self.VARIANT_ALIASES.get(self.model_name, 'Full Model'))

        self.revin = RevIN(num_features=self.enc_in)
        self.dropout = nn.Dropout(getattr(configs, 'dropout', 0.1))
        self.Linear_Baseline = FastCILinear(self.enc_in, self.seq_len, self.pred_len)

        if self.ablation_variant != 'w/o All Modules':
            self.fixed_trend = nn.AvgPool1d(kernel_size=25, stride=1, padding=0)
            self.decomp_trend = None
            if self.ablation_variant != 'w/o Gaussian Kernel':
                self.decomp_trend = AdaptiveGaussianTrend(channels=self.enc_in, max_kernel_size=25)

            self.freq_filter = None
            if self.ablation_variant != 'w/o Freq Filter':
                self.freq_filter = HamacherSpectralGate(
                    channels=self.enc_in,
                    seq_len=self.seq_len,
                    beta=getattr(configs, 'nullnorm_beta', 0.5),
                    learnable_beta=not getattr(configs, 'fixed_nullnorm_beta', False),
                    gate_init=getattr(configs, 'nullnorm_gate_init', 0.05),
                    learnable_gate=not getattr(configs, 'fixed_nullnorm_gate', False),
                )

            self.Linear_Trend = FastCILinear(self.enc_in, self.seq_len, self.pred_len)
            self.Linear_Residual = FastCILinear(self.enc_in, self.seq_len, self.pred_len)

        # 衰减系数初始化，使用 0.1 保证 0.1^2 = 0.01 的平缓衰减基准
            self.lambda_decay = nn.Parameter(torch.tensor(0.1))

            hetero_gate_init = float(max(1e-4, min(1.0 - 1e-4, getattr(configs, 'hetero_gate_init', 0.5))))
            if self.ablation_variant != 'w/o Gaussian Kernel':
                gaussian_gate_init = float(max(1e-4, min(1.0 - 1e-4, getattr(configs, 'gaussian_gate_init', 0.5))))
            self.hetero_gate_logit = nn.Parameter(
                torch.ones(1, self.enc_in, 1) * math.log(hetero_gate_init / (1.0 - hetero_gate_init))
            )
            if self.ablation_variant != 'w/o Gaussian Kernel':
                self.gaussian_gate_logit = nn.Parameter(
                    torch.ones(1, self.enc_in, 1) * math.log(gaussian_gate_init / (1.0 - gaussian_gate_init))
                )

            assert (self.freq_filter is None) == (self.ablation_variant == 'w/o Freq Filter')
            assert (self.decomp_trend is None) == (self.ablation_variant == 'w/o Gaussian Kernel')
            assert (not hasattr(self, 'gaussian_gate_logit')) == (self.ablation_variant == 'w/o Gaussian Kernel')

    def _fixed_trend(self, x_norm):
        x_pad = F.pad(x_norm, (12, 12), mode='replicate')
        return self.fixed_trend(x_pad)

    def _fused_prediction(self, x_norm, trend, use_freq=True):
        residual = x_norm - trend
        if use_freq:
            clean_residual = self.freq_filter(residual)
        else:
            clean_residual = residual

        pred_trend = self.Linear_Trend(trend)
        pred_residual = self.Linear_Residual(self.dropout(clean_residual))

        t_steps = torch.arange(1, self.pred_len + 1, dtype=torch.float32, device=x_norm.device).view(1, 1, -1)
        lam = (self.lambda_decay ** 2) + 1e-5
        alpha_t = 1.0 - torch.exp(-lam * t_steps)
        pred_fused = alpha_t * pred_trend + (1.0 - alpha_t) * pred_residual
        return pred_fused, residual

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, y_mark=None, batch_y=None):
        x = x_enc.permute(0, 2, 1)
        x_norm = self.revin(x, mode='norm')
        pred_base = self.Linear_Baseline(self.dropout(x_norm))
        if self.ablation_variant == 'w/o All Modules':
            out = self.revin(pred_base, mode='denorm').permute(0, 2, 1)
            return (out, x_norm) if self.return_residual else out
        fixed_trend = self._fixed_trend(x_norm)
        if self.ablation_variant == 'w/o Gaussian Kernel':
            merged_trend = fixed_trend
        else:
            gauss_trend = self.decomp_trend(x_norm)
            gaussian_gate = torch.sigmoid(self.gaussian_gate_logit).to(x_norm.dtype)
            merged_trend = fixed_trend + gaussian_gate * (gauss_trend - fixed_trend)
        correction, residual = self._fused_prediction(
            x_norm, merged_trend, use_freq=(self.ablation_variant != 'w/o Freq Filter')
        )
        hetero_gate = torch.sigmoid(self.hetero_gate_logit).to(x_norm.dtype)
        pred = pred_base + hetero_gate * (correction - pred_base)
        out = self.revin(pred, mode='denorm').permute(0, 2, 1)
        return (out, residual) if self.return_residual else out
