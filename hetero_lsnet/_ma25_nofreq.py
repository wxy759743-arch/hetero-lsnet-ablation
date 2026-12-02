"""R08: fixed MA25 and no frequency filter; common initialization with archived NoFreq."""
def make_ma25_nofreq(base_class,cfg):
    class MA25NoFreq(base_class):
        def __init__(self,configs):
            super().__init__(configs)
            assert self.ablation_variant=='w/o Freq Filter' and self.freq_filter is None
            self.decomp_trend=None
            del self.gaussian_gate_logit
            self.ablation_variant='w/o Gaussian Kernel'
        def _fused_prediction(self,x_norm,trend,use_freq=True):
            return super()._fused_prediction(x_norm,trend,use_freq=False)
    return MA25NoFreq(cfg)
