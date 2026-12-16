"""Three full depth Pantheon stages connected by causal hidden states."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import STAGES, ModelConfig
from .model import Block, EngineeringModule, KeyValueCache, RMSNorm

ARCHITECTURE = "pantheon-three-stage-v1"
STAGE_NAMES = ("start", "middle", "final")
TRILINEAR_RANK = 64


def pantheon_fingerprint(config: ModelConfig) -> str:
    body = {
        "architecture": ARCHITECTURE,
        "config": asdict(config),
        "stage_names": STAGE_NAMES,
        "trilinear_rank": min(TRILINEAR_RANK, config.width),
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def pantheon_parameter_count(config: ModelConfig) -> int:
    rank = min(TRILINEAR_RANK, config.width)
    return 3 * config.parameter_count() - 2 * config.vocab_size * config.width + 12 * config.width * rank


class TrilinearFusion(nn.Module):
    """Combine three causal streams with a learned factorized trilinear map."""

    def __init__(self, width: int) -> None:
        super().__init__()
        rank = min(TRILINEAR_RANK, width)
        self.input_projection = nn.Linear(width, rank, bias=False)
        self.output_projection = nn.Linear(width, rank, bias=False)
        self.previous_projection = nn.Linear(width, rank, bias=False)
        self.combine = nn.Linear(rank, width, bias=False)

    @staticmethod
    def normalize(value: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(value.float().square().mean(-1, keepdim=True) + 1e-6)
        return value * scale.to(value.dtype)

    def forward(
        self, stage_input: torch.Tensor, processed: torch.Tensor,
        previous: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if previous is None:
            previous = torch.cat((torch.zeros_like(processed[:, :1]), processed[:, :-1]), dim=1)
        a = self.input_projection(self.normalize(stage_input))
        b = self.output_projection(self.normalize(processed))
        c = self.previous_projection(self.normalize(previous))
        return self.combine(a * b * c)


@dataclass(frozen=True)
class StageCache:
    blocks: tuple[KeyValueCache, ...]
    previous_processed: torch.Tensor


class PantheonStage(nn.Module):
    """One independently weighted, full depth Pantheon processing stack."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.final_norm = RMSNorm(config.width)
        self.trilinear = TrilinearFusion(config.width)
        self.modular = config.modular
        self.module_rounds = config.module_rounds
        self.gradient_checkpointing = False
        if config.modular:
            self.modules_by_stage = nn.ModuleDict(
                {name: EngineeringModule(config) for name in STAGES}
            )
            self.router = nn.Linear(config.width, len(STAGES), bias=True)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        stage_input = hidden
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden = cast(torch.Tensor, checkpoint(block, hidden, use_reentrant=False))
            else:
                hidden = block(hidden)
        hidden, routes = self._route(hidden)
        hidden = hidden + self.trilinear(stage_input, hidden)
        return self.final_norm(hidden), routes

    def _route(self, hidden: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        routes: list[torch.Tensor] = []
        if self.modular:
            for _ in range(self.module_rounds):
                weights = self.router(hidden).softmax(-1)
                proposals = []
                for name in STAGES:
                    module = self.modules_by_stage[name]
                    if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                        proposal = cast(
                            torch.Tensor, checkpoint(module, hidden, use_reentrant=False)
                        )
                    else:
                        proposal = module(hidden)
                    proposals.append(proposal)
                hidden = hidden + (torch.stack(proposals, -2) * weights.unsqueeze(-1)).sum(-2)
                routes.append(weights)
        return hidden, routes

    def forward_with_cache(
        self, hidden: torch.Tensor, past: StageCache | None,
    ) -> tuple[torch.Tensor, StageCache]:
        if past is not None and (hidden.shape[1] != 1 or len(past.blocks) != len(self.blocks)):
            raise ValueError("cached stage updates require one token and matching layers")
        stage_input = hidden
        blocks: list[KeyValueCache] = []
        for index, module in enumerate(self.blocks):
            block = cast(Block, module)
            hidden, present = block.forward_with_cache(
                hidden, None if past is None else past.blocks[index]
            )
            blocks.append(present)
        hidden, _ = self._route(hidden)
        previous = None if past is None else past.previous_processed
        fused = hidden + self.trilinear(stage_input, hidden, previous)
        return self.final_norm(fused), StageCache(tuple(blocks), hidden[:, -1:].clone())


class ThreeStagePantheon(nn.Module):
    """Start, middle and final stacks with a shared token embedding and output head.

    The stages exchange hidden states, preserving gradients and the causal mask.
    Each stage has the full configured number of layers and its own router and
    processing modules. Names describe placement and imply no learned skills.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = ModelConfig() if config is None else config
        if type(self.config) is not ModelConfig:
            raise TypeError("config must be a ModelConfig")
        self.embedding = nn.Embedding(self.config.vocab_size, self.config.width)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        self.stages = nn.ModuleDict(
            {name: PantheonStage(self.config) for name in STAGE_NAMES}
        )
        self.gradient_checkpointing = False

    def fingerprint(self) -> str:
        return pantheon_fingerprint(self.config)

    def parameter_count(self) -> int:
        return pantheon_parameter_count(self.config)

    @classmethod
    def initialize_on_devices(
        cls, config: ModelConfig, devices: tuple[torch.device, torch.device, torch.device],
        dtype: torch.dtype,
    ) -> ThreeStagePantheon:
        """Allocate each stack directly on its destination without a full CPU copy."""
        with torch.device("meta"):
            model = cls(config).to(dtype=dtype)

        def initialize(module: nn.Module) -> None:
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

        model.embedding.to_empty(device=devices[0])
        model.embedding.apply(initialize)
        for name, device in zip(STAGE_NAMES, devices, strict=True):
            model.stages[name].to_empty(device=device)
            model.stages[name].apply(initialize)
        return model

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True
        for stage in self.stages.values():
            cast(PantheonStage, stage).gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False
        for stage in self.stages.values():
            cast(PantheonStage, stage).gradient_checkpointing = False

    def place_stages(self, devices: tuple[torch.device, torch.device, torch.device]) -> None:
        """Place stacks independently. The tied embedding and output live on device 0."""
        if len(devices) != 3:
            raise ValueError("exactly three stage devices are required")
        self.embedding.to(devices[0])
        for name, device in zip(STAGE_NAMES, devices, strict=True):
            self.stages[name].to(device)

    def _hidden(self, ids: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if ids.ndim != 2 or ids.dtype != torch.long:
            raise ValueError("ids must be a batch x sequence int64 tensor")
        if not 0 < ids.shape[1] <= self.config.max_sequence:
            raise ValueError("invalid sequence length")
        if bool(((ids < 0) | (ids >= self.config.vocab_size)).any()):
            raise ValueError("token ID out of configured vocabulary bounds")
        hidden = self.embedding(ids.to(self.embedding.weight.device))
        routes: list[torch.Tensor] = []
        for name in STAGE_NAMES:
            stage = cast(PantheonStage, self.stages[name])
            device = next(stage.parameters()).device
            hidden, stage_routes = stage(hidden.to(device))
            routes.extend(stage_routes)
        return hidden.to(self.embedding.weight.device), routes

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        hidden, routes = self._hidden(ids)
        return F.linear(hidden, self.embedding.weight), routes

    def forward_target_logits(self, ids: torch.Tensor, loss_start_index: int) -> torch.Tensor:
        if type(loss_start_index) is not int or not 0 < loss_start_index < ids.shape[1]:
            raise ValueError("loss_start_index must point inside the sequence")
        hidden, _ = self._hidden(ids)
        return F.linear(hidden[:, loss_start_index - 1 : -1], self.embedding.weight)

    def generation_hidden(
        self, ids: torch.Tensor, past: tuple[StageCache, ...] | None = None,
    ) -> tuple[torch.Tensor, tuple[StageCache, ...]]:
        if ids.ndim != 2 or ids.dtype != torch.long or not 0 < ids.shape[1] <= self.config.max_sequence:
            raise ValueError("invalid generation IDs")
        if bool(((ids < 0) | (ids >= self.config.vocab_size)).any()):
            raise ValueError("token ID out of configured vocabulary bounds")
        if past is not None and (len(past) != len(STAGE_NAMES) or ids.shape[1] != 1):
            raise ValueError("cached generation requires one token and three stage caches")
        hidden = self.embedding(ids.to(self.embedding.weight.device))
        caches: list[StageCache] = []
        for index, name in enumerate(STAGE_NAMES):
            stage = cast(PantheonStage, self.stages[name])
            device = next(stage.parameters()).device
            hidden, cache = stage.forward_with_cache(
                hidden.to(device), None if past is None else past[index]
            )
            caches.append(cache)
        return hidden.to(self.embedding.weight.device), tuple(caches)

    def generate(
        self, ids: torch.Tensor, *, max_new_tokens: int, eos_token_id: int | None = None
    ) -> torch.Tensor:
        """Greedy generation with separate attention and fusion caches per stage."""
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if ids.ndim != 2 or ids.shape[1] + max_new_tokens > self.config.max_sequence:
            raise ValueError("generation exceeds the maximum sequence length")
        if eos_token_id is not None and (
            type(eos_token_id) is not int or not 0 <= eos_token_id < self.config.vocab_size
        ):
            raise ValueError("eos_token_id is outside the vocabulary")
        generated = ids.clone()
        finished = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                hidden, caches = self.generation_hidden(generated)
                for index in range(max_new_tokens):
                    token = F.linear(hidden[:, -1], self.embedding.weight).argmax(-1)
                    token = token.to(ids.device)
                    if eos_token_id is not None:
                        token = torch.where(finished, torch.full_like(token, eos_token_id), token)
                        finished |= token == eos_token_id
                    generated = torch.cat((generated, token[:, None]), dim=1)
                    if eos_token_id is not None and bool(finished.all()):
                        break
                    if index + 1 < max_new_tokens:
                        hidden, caches = self.generation_hidden(token[:, None], caches)
        finally:
            self.train(was_training)
        return generated
