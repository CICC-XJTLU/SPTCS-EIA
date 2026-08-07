from __future__ import absolute_import, division, print_function, unicode_literals
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss, MSELoss, BCELoss
from .modeling_sentilr import BertEmbeddings, BertLayerNorm, BertModel, BertPreTrainedModel, gelu
from pytorch_transformers import RobertaConfig
from pytorch_transformers.modeling_roberta import ROBERTA_PRETRAINED_MODEL_ARCHIVE_MAP
logger = logging.getLogger(__name__)
class RobertaEmbeddings(BertEmbeddings):
    """Same as BertEmbeddings with a tiny tweak for positional embeddings indexing."""
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super(RobertaEmbeddings, self).__init__(config,
                                                pos_tag_embedding=pos_tag_embedding,
                                                senti_embedding=senti_embedding,
                                                polarity_embedding=polarity_embedding)
        self.padding_idx = 1
    def forward(self, input_ids, token_type_ids=None, position_ids=None,
                pos_tag_ids=None, senti_word_ids=None, polarity_ids=None):
        seq_length = input_ids.size(1)
        if position_ids is None:
            position_ids = torch.arange(self.padding_idx + 1,
                                        seq_length + self.padding_idx + 1,
                                        dtype=torch.long, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        return super(RobertaEmbeddings, self).forward(
            input_ids,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            pos_tag_ids=pos_tag_ids,
            senti_word_ids=senti_word_ids,
            polarity_ids=polarity_ids
        )
class RobertaModel(BertModel):
    config_class = RobertaConfig
    pretrained_model_archive_map = ROBERTA_PRETRAINED_MODEL_ARCHIVE_MAP
    base_model_prefix = "roberta"
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super(RobertaModel, self).__init__(config,
                                           pos_tag_embedding=pos_tag_embedding,
                                           senti_embedding=senti_embedding,
                                           polarity_embedding=polarity_embedding)
        self.embeddings = RobertaEmbeddings(config,
                                            pos_tag_embedding=pos_tag_embedding,
                                            senti_embedding=senti_embedding,
                                            polarity_embedding=polarity_embedding)
        self.init_weights()
    def forward(self, input_ids, visual=None, acoustic=None, visual_ids=None, acoustic_ids=None,
                pos_ids=None, senti_word_ids=None, polarity_ids=None, attention_mask=None,
                token_type_ids=None, position_ids=None, head_mask=None):
        if input_ids[:, 0].sum().item() != 0:
            logger.warning("A sequence with no special tokens has been passed to the RoBERTa model. "
                           "This model requires special tokens in order to work. "
                           "Please specify add_special_tokens=True in your encoding.")
        return super(RobertaModel, self).forward(
            input_ids,
            visual=visual, acoustic=acoustic,
            visual_ids=visual_ids, acoustic_ids=acoustic_ids,
            pos_ids=pos_ids,
            senti_word_ids=senti_word_ids,
            polarity_ids=polarity_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
        )
class RobertaLMHead(nn.Module):
    """Roberta Head for masked language modeling."""
    def __init__(self, config):
        super(RobertaLMHead, self).__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.layer_norm = BertLayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))
    def forward(self, features, **kwargs):
        x = self.dense(features)
        x = gelu(x)
        x = self.layer_norm(x)
        x = self.decoder(x) + self.bias
        return x
class _LazyLinear(nn.Module):
    """
    首次前向时按输入维度构建 Linear，便于自适应原始 A/V 特征维度。
    支持 [B,F] / [B,T,F] / [B,1,T,F]
    """
    def __init__(self, out_features, bias=True):
        super().__init__()
        self.out_features = out_features
        self.bias = bias
        self.linear = None
    def forward(self, x):
        if x is None:
            return None
        if x.dim() == 4 and x.size(1) == 1:
            x = x.squeeze(1)                          
        orig = x.shape
        if x.dim() == 2:
            x_2d = x
        elif x.dim() == 3:
            x_2d = x.reshape(-1, x.size(-1))           
        else:
            raise ValueError(f"_LazyLinear expects [B,F] or [B,T,F] (or [B,1,T,F]), got {orig}")
        in_features = x_2d.size(-1)
        if self.linear is None:
            self.linear = nn.Linear(in_features, self.out_features, bias=self.bias).to(x_2d.device)
        y = self.linear(x_2d)
        if len(orig) == 2:
            return y
        else:
            return y.view(*orig[:-1], self.out_features)
def _l2_normalize(x, dim=-1, eps=1e-8):
    return x / (x.norm(p=2, dim=dim, keepdim=True).clamp_min(eps))
class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None
class GradReverseLayer(nn.Module):
    def __init__(self, lambd=1.0):
        super().__init__()
        self.lambd = lambd
    def forward(self, x):
        return _GradReverse.apply(x, self.lambd)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
class SCEFPredictionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        H = config.hidden_size
        p = getattr(config, "hidden_dropout_prob", 0.1)
        self.num_labels = getattr(config, "num_labels", 1)
        self.H = H
        self._eps = 1e-6
        self.TGAP_phi = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, H), nn.GELU(),
            nn.Dropout(p),
            nn.Linear(H, H)
        )
        self.TGAP_rho = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, H), nn.GELU(),
            nn.Dropout(p),
            nn.Linear(H, H)
        )
        self.TGAP_gate = nn.Sequential(
            nn.Linear(H, H // 2), nn.GELU(),
            nn.Linear(H // 2, 1), nn.Sigmoid()
        )
        self.causal_rank = int(getattr(config, "causal_rank", max(32, H // 8)))
        self.cka_q = nn.Linear(H, self.causal_rank, bias=False)
        self.cka_k = nn.Linear(H, self.causal_rank, bias=False)
        self.cka_v = nn.Linear(H, H,               bias=False)
        self.cka_ln_qk = nn.LayerNorm(self.causal_rank)
        self.cka_ln_v  = nn.LayerNorm(H)
        self.anchor_gate = nn.Sequential(
            nn.Linear(3 * H, H), nn.GELU(),
            nn.Linear(H, 1), nn.Sigmoid()
        )
        self.a_proj = _LazyLinear(H)
        self.v_proj = _LazyLinear(H)
        self.use_causal_av = bool(getattr(config, "use_causal_av", True))
        self.ca_layers = int(getattr(config, "ca_layers", 1))          
        self.ca_kernel = int(getattr(config, "ca_kernel", 3))
        self.ca_dilation_base = int(getattr(config, "ca_dilation_base", 2))
        if self.use_causal_av:
            TCF_blocks = []
            for i in range(self.ca_layers):
                dil = self.ca_dilation_base ** i
                pad = dil * (self.ca_kernel - 1)             
                dw = nn.Conv1d(H, H, kernel_size=self.ca_kernel, dilation=dil,
                               groups=H, bias=False)
                pw = nn.Conv1d(H, H, kernel_size=1, bias=False)
                nn.init.kaiming_uniform_(dw.weight, a=math.sqrt(5))
                nn.init.xavier_uniform_(pw.weight)
                TCF_blocks.append(nn.ModuleDict({
                    "pad": nn.ConstantPad1d((pad, 0), 0.0),
                    "dw": dw,
                    "pw": pw,
                    "ln": nn.LayerNorm(H)
                }))
            self.TCF_blocks = nn.ModuleList(TCF_blocks)
        self.MFE_lowfreq_frac = float(getattr(config, "MFE_lowfreq_frac", 0.25))
        self.MFE_min_keep     = int(getattr(config, "MFE_min_keep", 8))
        self.mlp_tf = nn.Sequential(
            nn.LayerNorm(4 * H),
            nn.Linear(4 * H, 2 * H), nn.GELU(),
            nn.Dropout(p),
            nn.Linear(2 * H, H)
        )
        self.ERA_temp = float(getattr(config, "ERA_temp", 1.0))      
        self.ERA_energy = nn.Sequential(
            nn.LayerNorm(3 * H),
            nn.Linear(3 * H, H), nn.GELU(),
            nn.Linear(H, 3)
        )
        self.pre_ln = nn.LayerNorm(H)
        self.fc1 = nn.Linear(H, 2 * H)
        self.fc2 = nn.Linear(2 * H, H)
        self.dropout = nn.Dropout(p)
        self.out_proj = nn.Linear(H, self.num_labels)
        self.msd = int(getattr(config, "head_msd", 4))
        self.moddrop_p = float(getattr(config, "moddrop_p", 0.0))
        self.sp_align_w   = float(getattr(config, "sp_align_w",   0.1))
        self.sp_orth_w    = float(getattr(config, "sp_orth_w",    0.1))
        self.sp_privsep_w = float(getattr(config, "sp_privsep_w", 0.05))
        self.use_sp_adv   = bool(getattr(config, "use_sp_adv", False))
        self.sp_adv_w     = float(getattr(config, "sp_adv_w", 0.05))
        if self.use_sp_adv:
            adv_h = int(getattr(config, "sp_adv_hidden", 256))
            self.grl = GradReverseLayer(lambd=float(getattr(config, "sp_adv_lambda", 1.0)))
            self.sp_disc = nn.Sequential(nn.Linear(H, adv_h), nn.ReLU(), nn.Linear(adv_h, 3))
        self.last_sp_losses = {
            "align": torch.tensor(0.0),
            "orth": torch.tensor(0.0),
            "privsep": torch.tensor(0.0),
            "adv": torch.tensor(0.0),
        }
        self.last_analysis_metrics = {
            "nse_before": torch.tensor(0.0),
            "nse_after": torch.tensor(0.0),
            "nse_reduction": torch.tensor(0.0),
            "tji_audio_before": torch.tensor(0.0),
            "tji_audio_after": torch.tensor(0.0),
            "tji_audio_reduction": torch.tensor(0.0),
            "tji_visual_before": torch.tensor(0.0),
            "tji_visual_after": torch.tensor(0.0),
            "tji_visual_reduction": torch.tensor(0.0),
        }
    @staticmethod
    def _normalize_seq(x):
        if x is None: return None
        if x.dim() == 4 and x.size(1) == 1: x = x.squeeze(1)           
        if x.dim() == 2: x = x.unsqueeze(1)                            
        return x if x.dim() == 3 else None
    def _moddrop(self, z):
        if self.moddrop_p <= 0.0 or not self.training:
            return z
        keep = (torch.rand(z.size(0), 1, device=z.device) > self.moddrop_p).to(z.dtype)
        return z * keep
    @staticmethod
    def _cos(a, b, eps=1e-8):
        return F.cosine_similarity(a, b, dim=-1, eps=eps)
    @staticmethod
    def _proj(x, base, eps=1e-8):
        num = (x * base).sum(dim=-1, keepdim=True)
        den = (base * base).sum(dim=-1, keepdim=True).clamp_min(eps)
        return (num / den) * base
    def _normalized_saliency_entropy(self, saliency, attention_mask=None):
        saliency = saliency.clamp_min(0.0)
        if attention_mask is not None:
            mask = attention_mask.to(dtype=saliency.dtype)
            saliency = saliency * mask
            token_count = mask.sum(dim=1)
        else:
            token_count = saliency.new_full((saliency.size(0),), float(saliency.size(1)))
        p = saliency / saliency.sum(dim=1, keepdim=True).clamp_min(self._eps)
        entropy = -(p * torch.log(p + self._eps)).sum(dim=1)
        denom = torch.log(token_count.clamp_min(2.0))
        nse = torch.nan_to_num(entropy / denom)
        valid = token_count > 1
        if valid.any():
            return nse[valid].mean()
        return saliency.new_tensor(0.0)
    def _temporal_jitter_index(self, xH, ids=None):
        if xH is None or xH.dim() != 3:
            device = xH.device if xH is not None else self.out_proj.weight.device
            dtype = xH.dtype if xH is not None else self.out_proj.weight.dtype
            return torch.tensor(0.0, device=device, dtype=dtype)
        if xH.size(1) < 2:
            return torch.norm(xH, p=2, dim=-1).mean()
        jitter = torch.norm(xH[:, 1:, :] - xH[:, :-1, :], p=2, dim=-1)
        return torch.nan_to_num(jitter.mean())
    def _relative_reduction(self, before, after):
        return torch.nan_to_num((before - after) / before.abs().clamp_min(self._eps) * 100.0)
    def TGAP(self, features, attention_mask=None, return_saliency=False):
        B, L, H = features.shape
        phi = self.TGAP_phi(features)                                 
        g = self.TGAP_gate(phi)                                                
        if attention_mask is not None:
            g = g * attention_mask.to(dtype=g.dtype).unsqueeze(-1)
        cnt = g.sum(dim=1).clamp_min(1.0)                          
        pooled = torch.nan_to_num((g * phi).sum(dim=1) / cnt)
        zt = self.TGAP_rho(pooled)                                  
        zt = 0.5 * zt + 0.5 * features[:, 0, :]                        
        if return_saliency:
            saliency_before = features.detach().float().norm(p=2, dim=-1).to(features.dtype)
            saliency_after = g.squeeze(-1)
            return zt, saliency_before, saliency_after
        return zt
    def CKA(self, features, attention_mask=None):
        """
        Kernelized causal attention (positive features + prefix sums):
          out_t = (q_t^T * sum_{i<=t} k_i v_i^T) / (q_t^T * sum_{i<=t} k_i)
        使用 softplus(k) 保证非负；前缀和实现 O(L) 因果聚合；数值上加 eps 防 0 除。
        """
        B, L, H = features.shape
        q = self.cka_ln_qk(self.cka_q(features))
        k = self.cka_ln_qk(self.cka_k(features))
        k = F.softplus(k)                                           
        v = self.cka_ln_v(self.cka_v(features))                      
        if attention_mask is not None:
            m = attention_mask.to(dtype=k.dtype).unsqueeze(-1)           
            k = k * m
            v = v * m
        K_cum  = torch.cumsum(k, dim=1)                              
        KV_cum = torch.cumsum(k.unsqueeze(-1) * v.unsqueeze(2), dim=1)             
        num = torch.einsum('blr,blrh->blh', q, KV_cum)
        den = torch.einsum('blr,blr->bl',   q, K_cum).unsqueeze(-1).clamp_min(self._eps)
        out = num / den                                               
        out = torch.nan_to_num(out)
        if attention_mask is not None:
            m = attention_mask.to(dtype=out.dtype).unsqueeze(-1)           
            cnt = m.sum(dim=1).clamp_min(1.0)
            zc = (out * m).sum(dim=1) / cnt
        else:
            zc = out.mean(dim=1)
        return zc         
    def TCF(self, xH):
        if not self.use_causal_av or self.ca_layers == 0:
            return xH
        if xH.size(1) == 0:
            return xH
        y = xH.transpose(1, 2)                      
        for blk in self.TCF_blocks:
            y_in = y
            y = blk["pad"](y)                                 
            y = blk["dw"](y)
            y = F.gelu(y)
            y = blk["pw"](y)
            y = y + y_in                               
            yt = y.transpose(1, 2)                          
            yt = blk["ln"](yt)
            y  = yt.transpose(1, 2)
        return y.transpose(1, 2)
    def MFE(self, xH):                    
        B, T, H = xH.shape
        if T == 0:
            return torch.zeros(B, H, device=xH.device, dtype=xH.dtype)
        mean_t = xH.mean(dim=1)
        var_t  = (xH - mean_t.unsqueeze(1)).pow(2).mean(dim=1)
        std_t  = torch.sqrt(var_t.clamp_min(self._eps))
        max_t  = xH.amax(dim=1)
        Xf  = torch.fft.rfft(xH.float().cpu(), dim=1)
        mag = torch.sqrt(Xf.real**2 + Xf.imag**2)
        Tf  = mag.size(1)
        k_keep = max(1, min(Tf, max(self.MFE_min_keep, int(self.MFE_lowfreq_frac * Tf))))
        lowf = mag[:, :k_keep, :].mean(dim=1).to(device=xH.device, dtype=xH.dtype)
        z = torch.cat([mean_t, std_t, max_t, lowf], dim=-1)
        z = torch.nan_to_num(z)
        z = self.mlp_tf(z)
        return z         
    def CTHE(self, x, proj, return_seq=False):
        x = self._normalize_seq(x)
        if x is None:
            return (None, None) if return_seq else None
        xH_before = F.gelu(proj(x))                   
        xH_after = self.TCF(xH_before)                   
        z = self.MFE(xH_after)
        return (z, xH_before, xH_after) if return_seq else z
    def ERA(self, zt, za, zv):
        B, H = zt.shape
        a_avail = 1.0 if (za is not None) else 0.0
        v_avail = 1.0 if (zv is not None) else 0.0
        if za is None: za = torch.zeros(B, H, device=zt.device, dtype=zt.dtype)
        if zv is None: zv = torch.zeros(B, H, device=zt.device, dtype=zt.dtype)
        za = self._moddrop(za)
        zv = self._moddrop(zv)
        fused_in = torch.cat([zt, za, zv], dim=-1)                   
        logits32 = self.ERA_energy(fused_in.float())                
        logits32 = torch.nan_to_num(logits32)
        T = self.ERA_temp if self.ERA_temp > 0 else 1.0
        w = torch.softmax(-logits32 / T, dim=-1).to(zt.dtype)            
        avail = torch.tensor([1.0, a_avail, v_avail], device=zt.device, dtype=zt.dtype).view(1, 3)
        w = w * avail
        w = w / w.sum(dim=1, keepdim=True).clamp_min(self._eps)
        z = w[:, 0:1] * zt + w[:, 1:2] * za + w[:, 2:3] * zv         
        return z, (zt, za, zv, w)
    def forward(self, features, visual=None, visual_ids=None, acoustic=None, acoustic_ids=None,
                attention_mask=None, **kwargs):
        assert features.dim() == 3
        zTGAP, saliency_before, saliency_after = self.TGAP(features, attention_mask, return_saliency=True)
        z_CKA  = self.CKA(features, attention_mask)           
        g_in = torch.cat([zTGAP, z_CKA, features[:, 0, :]], dim=-1)
        g_a  = self.anchor_gate(g_in)                                          
        zt   = g_a * zTGAP + (1 - g_a) * z_CKA                       
        za, a_before, a_after = self.CTHE(acoustic, self.a_proj, return_seq=True)
        zv, v_before, v_after = self.CTHE(visual,   self.v_proj, return_seq=True)
        z, (zt_, za_, zv_, w_) = self.ERA(zt, za, zv)
        zt32 = zt_.float()
        za32 = (za_.float() if za is not None else torch.zeros_like(zt32))
        zv32 = (zv_.float() if zv is not None else torch.zeros_like(zt32))
        align_terms = []
        if za is not None: align_terms.append(1.0 - torch.nan_to_num(self._cos(zt32, za32)).mean())
        if zv is not None: align_terms.append(1.0 - torch.nan_to_num(self._cos(zt32, zv32)).mean())
        L_align = (torch.stack(align_terms).mean() if len(align_terms) else zt32.new_tensor(0.0))
        def _cos2(x, y):
            c = torch.nan_to_num(self._cos(x, y))
            return (c * c).mean()
        p_a = (za32 - self._proj(za32, zt32)) if za is not None else torch.zeros_like(zt32)
        p_v = (zv32 - self._proj(zv32, zt32)) if zv is not None else torch.zeros_like(zt32)
        L_orth    = 0.5 * (_cos2(zt32, p_a) + _cos2(zt32, p_v))
        L_privsep = _cos2(p_a, p_v)
        L_adv = zt32.new_tensor(0.0)
        if self.use_sp_adv:
            S = torch.stack([zt32, za32, zv32], dim=1)           
            avail = torch.tensor([1, int(za is not None), int(zv is not None)],
                                 device=zt32.device, dtype=torch.bool)
            logits = self.sp_disc(self.grl(S.reshape(-1, self.H)))
            labels = torch.tensor([0, 1, 2], device=zt32.device).repeat(zt32.size(0))
            mask = avail.repeat(zt32.size(0))
            if mask.any():
                L_adv = F.cross_entropy(logits[mask], labels[mask])
        self.last_sp_losses = {
            "align": L_align,
            "orth": L_orth,
            "privsep": L_privsep,
            "adv": L_adv
        }
        nse_before = self._normalized_saliency_entropy(saliency_before, attention_mask)
        nse_after = self._normalized_saliency_entropy(saliency_after, attention_mask)
        tji_audio_before = self._temporal_jitter_index(a_before)
        tji_audio_after = self._temporal_jitter_index(a_after)
        tji_visual_before = self._temporal_jitter_index(v_before)
        tji_visual_after = self._temporal_jitter_index(v_after)
        self.last_analysis_metrics = {
            "nse_before": nse_before,
            "nse_after": nse_after,
            "nse_reduction": self._relative_reduction(nse_before, nse_after),
            "tji_audio_before": tji_audio_before,
            "tji_audio_after": tji_audio_after,
            "tji_audio_reduction": self._relative_reduction(tji_audio_before, tji_audio_after),
            "tji_visual_before": tji_visual_before,
            "tji_visual_after": tji_visual_after,
            "tji_visual_reduction": self._relative_reduction(tji_visual_before, tji_visual_after),
            "token_saliency_entropy": nse_after,
            "tji_audio": tji_audio_after,
            "tji_visual": tji_visual_after,
            "analysis_valid": torch.tensor(1.0, device=z.device, dtype=z.dtype),
        }
        h  = self.pre_ln(z)
        h2 = self.fc2(self.dropout(F.gelu(self.fc1(h))))
        h  = z + self.dropout(h2)
        if self.training and self.msd > 1:
            logits = 0.0
            for _ in range(self.msd):
                logits = logits + self.out_proj(self.dropout(h))
            logits = logits / float(self.msd)
        else:
            logits = self.out_proj(self.dropout(h))
        return logits
class RobertaForSequenceClassification(BertPreTrainedModel):
    config_class = RobertaConfig
    pretrained_model_archive_map = ROBERTA_PRETRAINED_MODEL_ARCHIVE_MAP
    base_model_prefix = "roberta"
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super(RobertaForSequenceClassification, self).__init__(config)
        self.num_labels = config.num_labels
        self.roberta = RobertaModel(config,
                                    pos_tag_embedding=pos_tag_embedding,
                                    senti_embedding=senti_embedding,
                                    polarity_embedding=polarity_embedding)
        self.classifier = SCEFPredictionHead(config)
        self.init_weights()
    def forward(self, input_ids, visual=None, acoustic=None, visual_ids=None, acoustic_ids=None, pos_tag_ids=None,
                senti_word_ids=None, polarity_ids=None, attention_mask=None, token_type_ids=None,
                position_ids=None, head_mask=None, labels=None):
        outputs = self.roberta(
            input_ids,
            visual=visual,
            acoustic=acoustic,
            visual_ids=visual_ids,
            acoustic_ids=acoustic_ids,
            pos_ids=pos_tag_ids,
            senti_word_ids=senti_word_ids,
            polarity_ids=polarity_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
        )
        sequence_output = outputs[0]
        logits = self.classifier(
            sequence_output,
            visual=visual,
            visual_ids=visual_ids,
            acoustic=acoustic,
            acoustic_ids=acoustic_ids,
            attention_mask=attention_mask
        )
        total_loss = None
        if labels is not None:
            if self.num_labels == 1:
                total_loss = MSELoss()(logits.view(-1), labels.view(-1))
            else:
                total_loss = CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))
        sp = self.classifier.last_sp_losses
        reg = (
            self.classifier.sp_align_w   * sp["align"] +
            self.classifier.sp_orth_w    * sp["orth"] +
            self.classifier.sp_privsep_w * sp["privsep"] +
            (self.classifier.sp_adv_w * sp["adv"] if self.classifier.use_sp_adv else 0.0)
        )
        if total_loss is None:
            outputs = (logits,) + outputs[2:]
        else:
            total_loss = total_loss + reg
            outputs = (total_loss, logits) + outputs[2:]
        return outputs                                                 
class RobertaForMultiLabelClassification(BertPreTrainedModel):
    config_class = RobertaConfig
    pretrained_model_archive_map = ROBERTA_PRETRAINED_MODEL_ARCHIVE_MAP
    base_model_prefix = "roberta"
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super(RobertaForMultiLabelClassification, self).__init__(config)
        self.num_labels = config.num_labels
        self.roberta = RobertaModel(config,
                                    pos_tag_embedding=pos_tag_embedding,
                                    senti_embedding=senti_embedding,
                                    polarity_embedding=polarity_embedding)
        self.classifier = SCEFPredictionHead(config)
        self.sigmoid_layer = nn.Sigmoid()
        self.init_weights()
    def forward(self, input_ids, pos_tag_ids, senti_word_ids, polarity_ids,
                attention_mask=None, token_type_ids=None, position_ids=None, head_mask=None,
                labels=None):
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            pos_ids=pos_tag_ids,
            senti_word_ids=senti_word_ids,
            polarity_ids=polarity_ids
        )
        sequence_output = outputs[0]
        logits = self.classifier(sequence_output, attention_mask=attention_mask)
        logits = self.sigmoid_layer(logits)
        total_loss = None
        if labels is not None:
            if self.num_labels == 1:
                total_loss = MSELoss()(logits.view(-1), labels.view(-1))
            else:
                total_loss = BCELoss()(logits.view(-1), labels.view(-1))
        sp = self.classifier.last_sp_losses
        reg = (
            self.classifier.sp_align_w   * sp["align"] +
            self.classifier.sp_orth_w    * sp["orth"] +
            self.classifier.sp_privsep_w * sp["privsep"] +
            (self.classifier.sp_adv_w * sp["adv"] if self.classifier.use_sp_adv else 0.0)
        )
        if total_loss is None:
            outputs = (logits,) + outputs[2:]
        else:
            total_loss = total_loss + reg
            outputs = (total_loss, logits) + outputs[2:]
        return outputs                                                 
class RobertaForMultipleChoice(BertPreTrainedModel):
    config_class = RobertaConfig
    pretrained_model_archive_map = ROBERTA_PRETRAINED_MODEL_ARCHIVE_MAP
    base_model_prefix = "roberta"
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super(RobertaForMultipleChoice, self).__init__(config)
        self.roberta = RobertaModel(config,
                                    pos_tag_embedding=pos_tag_embedding,
                                    senti_embedding=senti_embedding,
                                    polarity_embedding=polarity_embedding)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.init_weights()
    def forward(
        self,
        input_ids, pos_tag_ids, senti_word_ids, polarity_ids,
        token_type_ids=None,
        attention_mask=None,
        labels=None,
        position_ids=None,
        head_mask=None,
    ):
        num_choices = input_ids.shape[1]
        flat_input_ids = input_ids.view(-1, input_ids.size(-1))
        flat_pos_tag_ids = pos_tag_ids.view(-1, pos_tag_ids.size(-1))
        flat_senti_word_ids = senti_word_ids.view(-1, senti_word_ids.size(-1))
        flat_polarity_ids = polarity_ids.view(-1, polarity_ids.size(-1))
        flat_position_ids = position_ids.view(-1, position_ids.size(-1)) if position_ids is not None else None
        flat_token_type_ids = token_type_ids.view(-1, token_type_ids.size(-1)) if token_type_ids is not None else None
        flat_attention_mask = attention_mask.view(-1, attention_mask.size(-1)) if attention_mask is not None else None
        outputs = self.roberta(
            flat_input_ids,
            position_ids=flat_position_ids,
            token_type_ids=flat_token_type_ids,
            attention_mask=flat_attention_mask,
            head_mask=head_mask,
            pos_ids=flat_pos_tag_ids,
            senti_word_ids=flat_senti_word_ids,
            polarity_ids=flat_polarity_ids
        )
        pooled_output = outputs[1]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        reshaped_logits = logits.view(-1, num_choices)
        outputs = (reshaped_logits,) + outputs[2:]
        if labels is not None:
            loss = CrossEntropyLoss()(reshaped_logits, labels)
            outputs = (loss,) + outputs
        return outputs                                                          
class RobertaForTokenClassification(BertPreTrainedModel):
    """逐 token 任务保持标准做法：不引入 A/V，避免维度不匹配。"""
    config_class = RobertaConfig
    pretrained_model_archive_map = ROBERTA_PRETRAINED_MODEL_ARCHIVE_MAP
    base_model_prefix = "roberta"
    def __init__(self, config, pos_tag_embedding=False, senti_embedding=False, polarity_embedding=False):
        super(RobertaForTokenClassification, self).__init__(config)
        self.num_labels = config.num_labels
        self.roberta = RobertaModel(config,
                                    pos_tag_embedding=pos_tag_embedding,
                                    senti_embedding=senti_embedding,
                                    polarity_embedding=polarity_embedding)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.init_weights()
    def forward(
        self,
        input_ids=None,
        pos_tag_ids=None,
        senti_word_ids=None,
        polarity_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        labels=None,
    ):
        outputs = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            pos_ids=pos_tag_ids,
            senti_word_ids=senti_word_ids,
            polarity_ids=polarity_ids
        )
        sequence_output = outputs[0]
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)
        outputs = (logits,) + outputs[2:]
        if labels is not None:
            loss_fct = CrossEntropyLoss(ignore_index=-1)
            if attention_mask is not None:
                active_loss = attention_mask.view(-1) == 1
                active_logits = logits.view(-1, self.num_labels)[active_loss]
                active_labels = labels.view(-1)[active_loss]
                loss = loss_fct(active_logits, active_labels)
            else:
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            outputs = (loss,) + outputs
        return outputs
