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
"""
from __future__ import annotations

import logging
import re
from typing import Any

import torch

logger = logging.getLogger(__name__)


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
    else:
        if mode == "bitfit":
            def keep(name: str) -> bool:
                return name.endswith(".bias")
        elif mode == "regex":
            pattern = re.compile(cfg["pattern"])

            def keep(name: str) -> bool:
                return pattern.search(name) is not None
        else:
            raise ValueError(f"unknown finetune_mode '{mode}' (full | bitfit | regex)")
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
