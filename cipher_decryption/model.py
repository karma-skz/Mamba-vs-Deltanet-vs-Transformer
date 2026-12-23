import torch
from torch import nn

from cipher_decryption.data import TASK
from cipher_decryption.vendor.mamba_py import RMSNorm


def build_model(config, vocabulary):
    return PositionalCipherModel(config, vocabulary)


# one output per ciphertext character: a plaintext character or BLANK
class PositionalCipherModel(nn.Module):
    def __init__(self, config, vocabulary):
        super().__init__()
        if (
            vocabulary.get("task") != TASK
            or vocabulary.get("input_policy") != "raw_ciphertext_learned_blank"
        ):
            raise ValueError("This checkpoint was not trained as a positional tagger")
        self.name = config["model"]
        self.vocabulary = vocabulary
        settings = config[self.name]
        width = settings["d_model"]
        self.source_embedding = nn.Embedding(
            vocabulary["source"]["size"], width, padding_idx=0
        )
        frequencies = torch.exp(
            -torch.log(torch.tensor(10000.0))
            * torch.arange(0, width, 2).float()
            / width
        )
        self.register_buffer("position_frequencies", frequencies, persistent=False)
        if self.name == "transformer":
            from cipher_decryption.transformer import TransformerBackbone

            self.backbone = TransformerBackbone(settings)
        elif self.name == "mamba":
            from cipher_decryption.mamba import MambaBackbone

            self.backbone = MambaBackbone(settings)
        elif self.name == "deltanet":
            from cipher_decryption.deltanet import DeltaNetBackbone

            self.backbone = DeltaNetBackbone(settings)
        elif self.name == "hybrid":
            from cipher_decryption.hybrid import HybridBackbone

            self.backbone = HybridBackbone(settings)
        else:
            raise ValueError(f"Unknown model: {self.name}")
        self.norm = RMSNorm(width) if self.name == "mamba" else nn.Identity()
        self.projection = nn.Linear(width, vocabulary["target"]["size"], bias=False)
        nn.init.normal_(self.source_embedding.weight, std=0.02)
        nn.init.normal_(self.projection.weight, std=0.02)
        with torch.no_grad():
            self.source_embedding.weight[0].zero_()

    def forward(self, batch):
        hidden_states = self.source_embedding(batch["source"])
        # positions are counted over the whole line, not just this chunk
        angles = batch["positions"].float()[..., None] * self.position_frequencies
        position_features = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
        hidden_states = hidden_states + position_features[..., : hidden_states.size(-1)].to(
            hidden_states.dtype
        )
        if self.name == "transformer":
            hidden_states = self.backbone(hidden_states)
        else:
            with torch.autocast(device_type=hidden_states.device.type, enabled=False):
                hidden_states = self.backbone(hidden_states.float())
        return self.projection(self.norm(hidden_states))
