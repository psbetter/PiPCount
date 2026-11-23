"""BERT text encoder with the same forward contract as ``VETextEncoder``.

The SAM3 VL backbone (``sam3.model.vl_combiner.SAM3VLBackbone``) calls its text
module as ``language_backbone(captions, input_boxes, device=device)`` and expects
a 3-tuple ``(text_attention_mask, text_memory, text_embeds)`` with the following
conventions:

- ``text_attention_mask``: ``[B, L]`` boolean, **True = padding** (it is fed to
  the transformer as a ``key_padding_mask``).
- ``text_memory``: ``[L, B, d_model]`` (sequence-first).
- ``text_embeds``: ``[L, B, *]``, the raw token embeddings before the encoder;
  only consumed for reset bookkeeping, shape is not critical.

This is deliberately simpler than GroundingDINO's ``BertModelWarper`` (no
sub-sentence / exemplar-token attention), which is sufficient for the
single-class counting prompts used by this project.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoTokenizer, BertModel


class BertTextEncoder(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        text_encoder_type: str = "bert-base-uncased",
        max_text_len: int = 256,
    ):
        super().__init__()
        # Named `bert` so the state-dict keys are `bert.embeddings.*`,
        # `bert.encoder.*`, `bert.pooler.*`, matching GroundingDINO checkpoints.
        self.bert = BertModel.from_pretrained(text_encoder_type)
        self.tokenizer = AutoTokenizer.from_pretrained(text_encoder_type)
        self.max_text_len = max_text_len
        self.resizer = nn.Linear(self.bert.config.hidden_size, d_model)

    @property
    def context_length(self) -> int:
        return self.max_text_len

    def forward(
        self,
        text: List[str],
        input_boxes: Optional[List] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert input_boxes is None or len(input_boxes) == 0, "box placeholders not supported"

        target_device = device if device is not None else self.resizer.weight.device

        tokenized = self.tokenizer(
            text,
            padding="longest",
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        )
        tokenized = {k: v.to(target_device) for k, v in tokenized.items()}

        bert_output = self.bert(**tokenized)
        hidden = bert_output.last_hidden_state  # [B, L, 768]

        text_memory = self.resizer(hidden).transpose(0, 1)  # [L, B, d_model]
        # HF attention_mask: 1 = real token, 0 = pad. SAM3 wants True = pad.
        text_attention_mask = tokenized["attention_mask"].eq(0)  # [B, L]
        text_embeds = hidden.transpose(0, 1)  # [L, B, 768]

        return text_attention_mask, text_memory, text_embeds
