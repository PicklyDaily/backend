from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

torch.backends.mkldnn.enabled = False
torch.set_num_threads(1)

from .config import SETTINGS


class QuestionConditionedAnswerModel(nn.Module):
    """
    Predicts P(answer | food, question) with a food encoder + question-specific heads.
    This gives us generalization beyond count tables and can be fine-tuned online.
    """

    def __init__(self, input_dim: int, answer_sizes: Sequence[int], latent_dim: int = SETTINGS.latent_dim):
        super().__init__()
        self.answer_sizes = list(answer_sizes)
        self.latent_dim = latent_dim
        self.food_encoder = nn.Sequential(
            nn.Linear(input_dim, SETTINGS.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(SETTINGS.hidden_dim),
            nn.Dropout(SETTINGS.dropout),
            nn.Linear(SETTINGS.hidden_dim, latent_dim),
            nn.GELU(),
            nn.LayerNorm(latent_dim),
        )
        self.question_embedding = nn.Embedding(len(answer_sizes), latent_dim)
        self.heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU(), nn.Linear(latent_dim, n)) for n in answer_sizes]
        )

    def encode_foods(self, food_features: torch.Tensor) -> torch.Tensor:
        return self.food_encoder(food_features)

    def logits_for_question(self, food_features: torch.Tensor, q_idx: int) -> torch.Tensor:
        z = self.encode_foods(food_features)
        q = self.question_embedding(torch.tensor(q_idx, device=food_features.device))
        h = z * q
        return self.heads[q_idx](h)

    def probs_for_question(self, food_features: torch.Tensor, q_idx: int) -> torch.Tensor:
        return F.softmax(self.logits_for_question(food_features, q_idx), dim=-1)

    def probs_all(self, food_features: torch.Tensor) -> List[torch.Tensor]:
        outputs: List[torch.Tensor] = []
        z = self.encode_foods(food_features)
        for q_idx, head in enumerate(self.heads):
            q = self.question_embedding(torch.tensor(q_idx, device=food_features.device))
            h = z * q
            outputs.append(F.softmax(head(h), dim=-1))
        return outputs


def pretrain_with_soft_labels(
    model: QuestionConditionedAnswerModel,
    food_features: torch.Tensor,
    soft_targets: Sequence[torch.Tensor],
    steps: int = SETTINGS.pretrain_steps,
    lr: float = SETTINGS.pretrain_lr,
) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        for q_idx, target in enumerate(soft_targets):
            optimizer.zero_grad()
            logits = model.logits_for_question(food_features, q_idx)
            log_probs = F.log_softmax(logits, dim=-1)
            loss = F.kl_div(log_probs, target, reduction="batchmean")
            loss.backward()
            optimizer.step()
    model.eval()


def fine_tune_online(
    model: QuestionConditionedAnswerModel,
    food_features: torch.Tensor,
    examples: Iterable[Tuple[int, int, int, float]],
    steps: int = SETTINGS.online_steps,
    lr: float = SETTINGS.online_lr,
) -> None:
    examples = list(examples)
    if not examples:
        return

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()

    # Group examples by question so each step stays numerically stable and easy to debug.
    grouped: List[Tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]] = []
    by_question = {}
    for food_i, q_i, ans_i, weight in examples:
        by_question.setdefault(q_i, []).append((food_i, ans_i, weight))

    for q_i, bucket in by_question.items():
        foods = torch.tensor([x[0] for x in bucket], dtype=torch.long)
        answers = torch.tensor([x[1] for x in bucket], dtype=torch.long)
        weights = torch.tensor([float(x[2]) for x in bucket], dtype=torch.float32)
        grouped.append((foods, q_i, answers, weights))

    for _ in range(steps):
        for foods, q_i, answers, weights in grouped:
            optimizer.zero_grad()
            logits = model.logits_for_question(food_features[foods], q_i)
            ce = F.cross_entropy(logits, answers, reduction="none")
            loss = (ce * weights).mean()
            loss.backward()
            optimizer.step()

    model.eval()
