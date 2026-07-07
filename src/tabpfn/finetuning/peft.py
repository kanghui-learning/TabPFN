"""Parameter-selection hook for PEFT-style finetuning (ttc-dev fork addition).

select_trainable() decides which parameters the finetuning optimizer sees; everything else is
frozen (requires_grad=False). Wired into FinetunedTabPFNBase via the `finetune_mode` /
`finetune_cfg` constructor arguments.

Modes:
    full    all parameters, requires_grad untouched (the original behavior — must stay
            equivalent to upstream; guarded by the validation ladder's identity rungs)
    bitfit  bias terms only (BitFit, Ben Zaken et al. 2022)
    regex   parameters whose fully-qualified name matches finetune_cfg["pattern"] — the
            explicit form of "train only these layers"; inspect names first via
            `[n for n, _ in estimator.model_.named_parameters()]`
    lora    inject low-rank adapters (Hu et al. 2021) into the nn.Linear MODULES whose name
            matches finetune_cfg["pattern"], freeze the base weights, train only the adapters.
            finetune_cfg: {pattern, r=8, alpha=16, dropout=0.0}. NB pattern matches MODULE names
            (e.g. "...attention.q_proj"), not parameter names — inspect via
            `[n for n, m in estimator.model_.named_modules() if isinstance(m, torch.nn.Linear)]`.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class LoRALinear(torch.nn.Module):
    """Wrap an nn.Linear with a frozen base + a trainable low-rank update B@A·(alpha/r).

    B is zero-initialized so the adapter starts as a no-op (forward == base): injection is
    therefore behavior-preserving, which also means a never-improved fit (best_epoch=-1) restored
    to these init weights reproduces base exactly — consistent with the base fall-back.
    """

    def __init__(self, base: torch.nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        if int(r) <= 0:
            raise ValueError(f"LoRA rank must be a positive int, got r={r!r}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        w = base.weight
        self.lora_A = torch.nn.Parameter(torch.empty(self.r, base.in_features, device=w.device, dtype=w.dtype))
        self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, self.r, device=w.device, dtype=w.dtype))
        torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_dropout = torch.nn.Dropout(dropout) if dropout and dropout > 0 else torch.nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # base(x) + (x A^T) B^T · scaling
        return self.base(x) + F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B) * self.scaling


def inject_lora(
    model: torch.nn.Module, pattern: str, r: int, alpha: float, dropout: float, seed: int = 0
) -> int:
    """Replace every nn.Linear whose module name matches `pattern` with a LoRALinear. In-place;
    returns the number of layers wrapped.

    The adapter init (kaiming on lora_A) is made reproducible by seeding the RNG to `seed` for the
    duration of injection, inside a fork_rng so the global RNG the training loop later relies on is
    left untouched. Without this, lora_A would draw from the un-seeded global RNG (injection runs
    before infer_random_state), so identical random_state gave different adapters across runs.
    """
    rx = re.compile(pattern)
    targets = [
        (n, m) for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and rx.search(n)
    ]
    cuda_idx = sorted({p.device.index for p in model.parameters()
                       if p.is_cuda and p.device.index is not None})
    with torch.random.fork_rng(devices=cuda_idx, enabled=True):
        torch.manual_seed(int(seed))
        for name, lin in targets:
            parent_path, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            setattr(parent, attr, LoRALinear(lin, r=r, alpha=alpha, dropout=dropout))
    return len(targets)


class DiagScale(torch.nn.Module):
    """Wrap a SoftmaxScalingMLP with a frozen base + a trainable per-(head,dim) multiplier 1+delta.

    delta is zero-initialized so injection starts as a no-op (forward == base). This is the direct,
    minimal parameterization of the "diagonal similarity metric" hypothesis: rather than finetuning
    base_mlp, learn a bare constant scale on the query, q̃ = base(q,n) * (1+delta). delta [H,D] is then
    literally the learned metric correction (readable without reconstructing s from base_mlp weights).
    Mirrors LoRALinear: frozen base, zero-init adapter, wrapped in place at select_trainable time
    (after the checkpoint load), so it never interferes with strict loading.
    """

    def __init__(self, base: torch.nn.Module):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        h, d = int(base.num_heads), int(base.head_dim)
        ref = next(self.base.parameters())
        self.delta = torch.nn.Parameter(torch.zeros(h, d, device=ref.device, dtype=ref.dtype))

    def forward(self, q: torch.Tensor, n: int) -> torch.Tensor:  # base(q,n) * (1+delta), [B,S,H,D]*[H,D]
        return self.base(q, n) * (1.0 + self.delta)


def inject_diagscale(model: torch.nn.Module, pattern: str) -> int:
    """Replace every SoftmaxScalingMLP whose MODULE name matches `pattern` with a DiagScale wrapper.
    In-place; returns the number wrapped. No RNG needed (delta is deterministic zero-init)."""
    rx = re.compile(pattern)
    targets = [(n, m) for n, m in model.named_modules()
               if type(m).__name__ == "SoftmaxScalingMLP" and rx.search(n)]
    for name, mod in targets:
        parent_path, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, attr, DiagScale(mod))
    return len(targets)


def select_trainable(
    model: torch.nn.Module,
    mode: str = "full",
    **cfg: Any,
) -> list[torch.nn.Parameter]:
    """Freeze/unfreeze `model`'s parameters per `mode`; return the trainable parameters."""
    named = list(model.named_parameters())
    n_total = sum(p.numel() for _, p in named)

    if mode == "full":
        selected = [p for _, p in named]  # requires_grad untouched: exact upstream behavior
    elif mode == "lora":
        n_wrapped = inject_lora(
            model,
            pattern=cfg["pattern"],
            r=int(cfg.get("r", 8)),
            alpha=float(cfg.get("alpha", 16)),
            dropout=float(cfg.get("dropout", 0.0)),
            seed=int(cfg.get("seed", 0)),
        )
        if n_wrapped == 0:
            raise ValueError(f"finetune_mode='lora' (cfg={cfg}) matched 0 nn.Linear modules")
        selected = []
        for name, param in model.named_parameters():  # re-enumerate: adapters now exist
            train = name.endswith(".lora_A") or name.endswith(".lora_B")
            param.requires_grad_(train)
            if train:
                selected.append(param)
        if not selected:  # wrapped Linears but no adapter params — should never happen, guard anyway
            raise ValueError(f"finetune_mode='lora' wrapped {n_wrapped} module(s) but selected 0 params")
        logger.info("finetune_mode=lora: wrapped %d Linear module(s)", n_wrapped)
    elif mode == "diagscale":
        n_wrapped = inject_diagscale(model, pattern=cfg["pattern"])
        if n_wrapped == 0:
            raise ValueError(f"finetune_mode='diagscale' (cfg={cfg}) matched 0 SoftmaxScalingMLP modules")
        selected = []
        for name, param in model.named_parameters():  # re-enumerate: delta params now exist
            train = name.endswith(".delta")
            param.requires_grad_(train)
            if train:
                selected.append(param)
        if not selected:
            raise ValueError(f"finetune_mode='diagscale' wrapped {n_wrapped} module(s) but selected 0 params")
        logger.info("finetune_mode=diagscale: wrapped %d SoftmaxScalingMLP module(s)", n_wrapped)
    else:
        if mode == "bitfit":
            def keep(name: str) -> bool:
                return name.endswith(".bias")
        elif mode == "regex":
            pattern = re.compile(cfg["pattern"])

            def keep(name: str) -> bool:
                return pattern.search(name) is not None
        else:
            raise ValueError(f"unknown finetune_mode '{mode}' (full | bitfit | regex | lora | diagscale)")
        selected = []
        for name, param in named:
            train = keep(name)
            param.requires_grad_(train)
            if train:
                selected.append(param)
        if not selected:
            raise ValueError(f"finetune_mode='{mode}' (cfg={cfg}) selected 0 parameters")

    n_selected = sum(p.numel() for p in selected)
    msg = (
        f"finetune_mode={mode}: trainable {n_selected:,} / {n_total:,} params "
        f"({100 * n_selected / n_total:.2f}%)"
    )
    logger.info(msg)
    print(f"[tabpfn.finetuning.peft] {msg}", flush=True)  # ensure visibility in job logs
    return selected
