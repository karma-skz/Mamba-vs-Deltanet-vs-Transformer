# trimmed from fla-org/flash-linear-attention (MIT), see SOURCES.md
import torch
from torch import nn
from torch.nn import functional as F

from cipher_decryption.inductor_settings import (
    ensure_recompile_budget,
    precision_preserving_options,
)

COMPILE_MAXIMUM_LENGTH = 1024
_compiled_kernels = {}
_compile = False


def set_compile(enabled):
    global _compile
    _compile = bool(enabled)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        rstd = 1 / torch.sqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return (x * rstd * self.weight.float()).to(dtype)


class ShortConvolution(nn.Conv1d):
    def __init__(self, hidden_size, kernel_size):
        super().__init__(
            hidden_size,
            hidden_size,
            kernel_size,
            padding=kernel_size - 1,
            groups=hidden_size,
            bias=False,
        )

    def forward(self, x):
        channels = x.transpose(1, 2)
        dtype = channels.dtype
        low_precision = (torch.float16, torch.bfloat16)
        compute = dtype
        if dtype in low_precision or self.weight.dtype in low_precision:
            compute = torch.float32
        output = F.conv1d(
            channels.to(compute),
            self.weight.to(compute),
            padding=self.kernel_size[0] - 1,
            groups=self.groups,
        )[..., : channels.shape[-1]]
        return F.silu(output).to(dtype).transpose(1, 2)


# delta rule (Yang et al. 2024): instead of just adding k v to the memory S,
# first read what S already returns for k and write only the correction
def delta_rule_recurrence(q, k, v, beta):
    orig_dtype = q.dtype
    b, h, l, d_k = q.shape
    q, k, v, beta = map(lambda x: x.float(), [q, k, v, beta])
    d_v = v.shape[-1]
    o = torch.zeros_like(v)
    S = torch.zeros(b, h, d_k, d_v).to(v)
    q = q * d_k ** (-0.5)
    if beta.ndim < v.ndim:
        beta = beta[..., None]
    for i in range(l):
        _k = k[:, :, i]
        _q = q[:, :, i]
        _v = v[:, :, i].clone()
        beta_i = beta[:, :, i]
        _v = _v - (S.clone() * _k[..., None]).sum(-2)
        _v = _v * beta_i
        S = S.clone() + _k.unsqueeze(-1) * _v.unsqueeze(-2)
        o[:, :, i] = torch.einsum('bhd,bhdm->bhm', _q, S)
    return o.to(orig_dtype)


def _split_chunks(x, size):
    b, h, length, width = x.shape
    return x.reshape(b, h, length // size, size, width)


# same result, a chunk at a time: matrix products inside a chunk,
# and only S is passed from one chunk to the next
def delta_rule_chunkwise(q, k, v, beta, chunk_size=32):
    b, h, l, d_k = q.shape
    d_v = v.shape[-1]
    q = q * d_k ** (-0.5)
    v = v * beta[..., None]
    k_beta = k * beta[..., None]
    assert l % chunk_size == 0
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0)
    q, k, v, k_beta = map(lambda x: _split_chunks(x, chunk_size), [q, k, v, k_beta])
    attn = -(k_beta @ k.transpose(-1, -2)).masked_fill(mask, 0)
    # forward substitution for the inverse of the unit triangular matrix
    for i in range(1, chunk_size):
        attn[..., i, :i] = attn[..., i, :i] + (attn[..., i, :, None].clone() * attn[..., :, :i].clone()).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=torch.float, device=q.device)
    u = attn @ v
    w = attn @ k_beta
    S = k.new_zeros(b, h, d_k, d_v)
    o = torch.zeros_like(v)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=1)
    for i in range(0, l // chunk_size):
        q_i, k_i = (q[:, :, i], k[:, :, i])
        attn = (q_i @ k_i.transpose(-1, -2)).masked_fill_(mask, 0)
        u_i = u[:, :, i] - w[:, :, i] @ S
        o_inter = q_i @ S
        o[:, :, i] = o_inter + attn @ u_i
        S = S + k_i.transpose(-1, -2) @ u_i
    return o.reshape(b, h, l, d_v)


def _compiled_kernel(q, v, padded_length, chunk_size):
    key = (q.device, q.dtype, q.shape[1], q.shape[-1], v.shape[-1], padded_length, chunk_size)
    if key not in _compiled_kernels:
        ensure_recompile_budget()
        _compiled_kernels[key] = torch.compile(
            delta_rule_chunkwise,
            backend="inductor",
            fullgraph=True,
            dynamic=True,
            options=precision_preserving_options(),
        )
    return _compiled_kernels[key]


def delta_rule(q, k, v, beta, chunk_size=32):
    input_dtype, length = q.dtype, q.shape[1]
    with torch.autocast(device_type=q.device.type, enabled=False):
        q = F.normalize(q.transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k.transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        v = v.transpose(1, 2).float()
        beta = beta.transpose(1, 2).float()
        # short inputs just run step by step
        if length <= 64:
            output = delta_rule_recurrence(q, k, v, beta)
            return output.transpose(1, 2).to(input_dtype)
        compile_now = (
            _compile
            and q.device.type == "cuda"
            and torch.is_grad_enabled()
            and length <= COMPILE_MAXIMUM_LENGTH
        )
        if compile_now:
            padded = max(chunk_size, 1 << (length - 1).bit_length())
        else:
            padded = length + (-length) % chunk_size
        if padded > length:
            padding = padded - length
            q = F.pad(q, (0, 0, 0, padding))
            k = F.pad(k, (0, 0, 0, padding))
            v = F.pad(v, (0, 0, 0, padding))
            beta = F.pad(beta, (0, padding))
        kernel = _compiled_kernel(q, v, padded, chunk_size) if compile_now else delta_rule_chunkwise
        output = kernel(q, k, v, beta, chunk_size=chunk_size)
    return output[:, :, :length].transpose(1, 2).to(input_dtype)


class DeltaNet(nn.Module):
    def __init__(self, hidden_size, expand_k, expand_v, num_heads, conv_size, norm_eps):
        super().__init__()
        self.num_heads = num_heads
        self.key_dim = round(hidden_size * expand_k)
        self.value_dim = round(hidden_size * expand_v)
        self.head_k_dim = self.key_dim // num_heads
        self.head_v_dim = self.value_dim // num_heads
        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.q_conv1d = ShortConvolution(self.key_dim, conv_size)
        self.k_conv1d = ShortConvolution(self.key_dim, conv_size)
        self.v_conv1d = ShortConvolution(self.value_dim, conv_size)
        self.o_norm = RMSNorm(self.head_v_dim, eps=norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(self, hidden_states):
        batch_size, length, _ = hidden_states.shape
        q = self.q_conv1d(self.q_proj(hidden_states))
        k = self.k_conv1d(self.k_proj(hidden_states))
        v = self.v_conv1d(self.v_proj(hidden_states))
        q = q.reshape(batch_size, length, self.num_heads, self.head_k_dim)
        k = k.reshape(batch_size, length, self.num_heads, self.head_k_dim)
        v = v.reshape(batch_size, length, self.num_heads, self.head_v_dim)
        beta = self.b_proj(hidden_states).sigmoid()
        output = self.o_norm(delta_rule(q, k, v, beta))
        return self.o_proj(output.flatten(-2))


class GatedMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DeltaNetBlock(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = DeltaNet(
            config.hidden_size,
            config.expand_k,
            config.expand_v,
            config.num_heads,
            config.conv_size,
            config.norm_eps,
        )
        self.mlp_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.mlp = GatedMLP(config.hidden_size, config.intermediate_size)

    def forward(self, hidden_states):
        hidden_states = hidden_states + self.attn(self.attn_norm(hidden_states))
        return hidden_states + self.mlp(self.mlp_norm(hidden_states))
