"""R04 candidate; no training entry point. Construct Full first to retain RNG ordering."""
import torch
def make_three_head_z(full_class, cfg):
    class ThreeHeadZ(full_class):
        def __init__(self, configs):
            super().__init__(configs)
            assert self.ablation_variant == "Full Model"
            assert self.seq_len == 336 and self.dropout.p == 0.1
            assert not self.return_residual
            # Remove inactive preprocessing parameters, not dummy/trainable placeholders.
            for name in ("fixed_trend", "decomp_trend", "freq_filter", "gaussian_gate_logit"):
                delattr(self, name)
        def forward(self, x_enc, x_mark_enc=None, x_dec=None, y_mark=None, batch_y=None):
            z = self.revin(x_enc.permute(0, 2, 1), mode="norm")
            p0 = self.Linear_Baseline(self.dropout(z))
            pt = self.Linear_Trend(z)
            pr = self.Linear_Residual(self.dropout(z))
            t = torch.arange(1, self.pred_len+1, dtype=torch.float32, device=z.device).view(1,1,-1)
            lam = self.lambda_decay**2 + 1e-5
            rho = 1.0 - torch.exp(-lam*t)
            corr = rho*pt+(1.0-rho)*pr
            xi = torch.sigmoid(self.hetero_gate_logit).to(z.dtype)
            pred = p0+xi*(corr-p0)
            return self.revin(pred, mode="denorm").permute(0,2,1)
    return ThreeHeadZ(cfg)
