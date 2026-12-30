#!/usr/bin/env python
"""
OncoVariant v2.0 — Siamese DNA Foundation Model (Nucleotide Transformer v2-50M + LoRA).

Architecture:
1. Pretrained Multi-Species Backbone: InstaDeepAI/nucleotide-transformer-v2-50m-multi-species
   (12-layer ESM Transformer, 512-dim, 6-mer tokenization, pretrained across 850+ species).
2. Parameter-Efficient Fine-Tuning (PEFT): LoRA adapters (r=8) on query/key/value projections
   (<1% trainable parameters, fits comfortably inside 4 GB VRAM with FP16 AMP).
3. Siamese Differential Fusion:
   - Extracts mutation-centered (5-token window) and sequence-global embeddings for Ref & Alt.
   - Computes evolutionary Log-Likelihood Ratio (LLR) shift from frozen pretrained LM head.
   - Fuses [alt_center, alt_center - ref_center, |alt_center - ref_center|, alt_global - ref_global,
     cosine_sim, l2_dist, llr_shift, is_indel] into a LayerNorm + GELU MLP head.
4. Explainable AI (XAI):
   - Extracts last-layer multi-head self-attention delta |A_alt - A_ref| across 6-mer bins
     to highlight disrupted DNA motifs around the mutation site.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForMaskedLM
from peft import LoraConfig, get_peft_model


DEFAULT_MODEL_ID = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"


class OncoVariantNTModel(nn.Module):
    """
    Siamese Nucleotide Transformer v2-50M + LoRA model for Clinical Variant Pathogenicity Prediction.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        head_dropout: float = 0.25,
        window_size: int = 510,
    ):
        super().__init__()
        self.model_id = model_id
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.head_dropout = head_dropout
        self.window_size = window_size

        # Load pretrained MLM (backbone + multi-species LM head)
        mlm = AutoModelForMaskedLM.from_pretrained(model_id, trust_remote_code=True)
        self.hidden_size = mlm.config.hidden_size  # 512 for NT-v2-50M

        # Keep frozen pretrained LM head for evolutionary log-likelihood ratio (LLR)
        self.lm_head = mlm.lm_head
        for p in self.lm_head.parameters():
            p.requires_grad = False

        # Attach LoRA to ESM backbone attention projections
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["query", "key", "value"],
            bias="none",
        )
        self.backbone = get_peft_model(mlm.esm, lora_cfg)

        # Fusion dimension:
        # [alt_center (512), delta_center (512), abs_delta_center (512), delta_global (512)] + 4 scalars
        fused_dim = self.hidden_size * 4 + 4
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(head_dropout * 0.5),
            nn.Linear(64, 1),
        )

    def _encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_attentions: bool = False,
    ):
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            return_dict=True,
        )
        hidden = out.last_hidden_state  # (B, L, H)
        B, L, H = hidden.shape

        # Center 5-token pooling around mutation site (token index L // 2)
        center = L // 2
        c_start = max(1, center - 2)
        c_end = min(L, center + 3)
        center_emb = hidden[:, c_start:c_end, :].mean(dim=1)  # (B, H)

        # Masked global mean pooling (excluding [CLS] at index 0)
        seq_mask = attention_mask.clone().float()
        seq_mask[:, 0] = 0.0
        denom = seq_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        global_emb = (hidden * seq_mask.unsqueeze(-1)).sum(dim=1) / denom  # (B, H)

        # Pretrained multi-species log-probability over the central window (evolutionary fitness proxy)
        with torch.no_grad():
            center_hidden = hidden[:, c_start:c_end, :]
            center_logits = self.lm_head(center_hidden)  # (B, C, V)
            log_probs = F.log_softmax(center_logits.float(), dim=-1)
            target_tokens = input_ids[:, c_start:c_end].unsqueeze(-1)
            token_ll = log_probs.gather(dim=-1, index=target_tokens).squeeze(-1)  # (B, C)
            center_ll = token_ll.mean(dim=1, keepdim=True)  # (B, 1)

        last_attn = out.attentions[-1] if (output_attentions and out.attentions) else None
        return center_emb, global_emb, center_ll, last_attn

    def forward(
        self,
        ref_input_ids: torch.Tensor,
        ref_attention_mask: torch.Tensor,
        alt_input_ids: torch.Tensor,
        alt_attention_mask: torch.Tensor,
        is_indel: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
    ) -> Dict[str, torch.Tensor]:
        ref_center, ref_global, ref_ll, ref_attn = self._encode(
            ref_input_ids, ref_attention_mask, output_attentions=output_attentions
        )
        alt_center, alt_global, alt_ll, alt_attn = self._encode(
            alt_input_ids, alt_attention_mask, output_attentions=output_attentions
        )

        # Siamese differential representations
        delta_center = alt_center - ref_center
        abs_delta_center = torch.abs(delta_center)
        delta_global = alt_global - ref_global

        # Scalar biological shift features
        cos_sim = F.cosine_similarity(ref_center.float(), alt_center.float(), dim=-1).unsqueeze(-1)
        semantic_shift = 1.0 - cos_sim  # higher = larger semantic disruption
        l2_dist = torch.norm(delta_center.float(), p=2, dim=-1, keepdim=True) / (self.hidden_size ** 0.5)
        llr_shift = (alt_ll - ref_ll).clamp(-10.0, 10.0) / 5.0  # negative = evolutionarily deleterious

        if is_indel is None:
            is_indel_feat = torch.zeros_like(cos_sim)
        else:
            is_indel_feat = is_indel.float().view(-1, 1).to(cos_sim.device)

        fused = torch.cat(
            [
                alt_center.float(),
                delta_center.float(),
                abs_delta_center.float(),
                delta_global.float(),
                semantic_shift,
                l2_dist,
                llr_shift,
                is_indel_feat,
            ],
            dim=-1,
        )

        logits = self.classifier(fused)  # (B, 1)
        result = {
            "logits": logits,
            "semantic_shift": semantic_shift,
            "llr_shift": llr_shift,
        }

        if output_attentions and ref_attn is not None and alt_attn is not None:
            # Compute token-level attention received (average over heads & queries, excluding [CLS])
            # ref_attn / alt_attn shape: (B, Heads, L, L)
            ref_imp = ref_attn.float().mean(dim=(1, 2))[:, 1:]  # (B, L-1)
            alt_imp = alt_attn.float().mean(dim=(1, 2))[:, 1:]  # (B, L-1)
            delta_imp = torch.abs(alt_imp - ref_imp)
            # Combine attention intensity + mutation-induced shift
            xai_score = 0.5 * alt_imp + 0.5 * delta_imp
            xai_max = xai_score.max(dim=-1, keepdim=True).values.clamp(min=1e-8)
            result["xai_attention"] = xai_score / xai_max
            result["xai_delta"] = delta_imp / delta_imp.max(dim=-1, keepdim=True).values.clamp(min=1e-8)

        return result

    def save_checkpoint(self, save_path: Path, metadata: Optional[dict] = None) -> None:
        """Save only trainable LoRA weights + classification head (~2-3 MB)."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        lora_state = {
            k: v.detach().cpu()
            for k, v in self.backbone.state_dict().items()
            if "lora_" in k
        }
        payload = {
            "model_id": self.model_id,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "head_dropout": self.head_dropout,
            "window_size": self.window_size,
            "lora_state_dict": lora_state,
            "classifier_state_dict": {
                k: v.detach().cpu() for k, v in self.classifier.state_dict().items()
            },
            "metadata": metadata or {},
        }
        torch.save(payload, save_path)

    @classmethod
    def load_checkpoint(cls, ckpt_path: Path, device: torch.device) -> Tuple["OncoVariantNTModel", dict]:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = cls(
            model_id=ckpt.get("model_id", DEFAULT_MODEL_ID),
            lora_r=ckpt.get("lora_r", 8),
            lora_alpha=ckpt.get("lora_alpha", 16),
            lora_dropout=ckpt.get("lora_dropout", 0.1),
            head_dropout=ckpt.get("head_dropout", 0.25),
            window_size=ckpt.get("window_size", 510),
        )
        missing, unexpected = model.backbone.load_state_dict(ckpt["lora_state_dict"], strict=False)
        model.classifier.load_state_dict(ckpt["classifier_state_dict"])
        model.to(device)
        model.eval()
        return model, ckpt.get("metadata", {})


def get_nt_tokenizer(model_id: str = DEFAULT_MODEL_ID):
    return AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
