from __future__ import annotations

import json
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from .config import SETTINGS


@dataclass(frozen=True)
class AnswerOption:
    id: str
    label: str


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    answers: List[AnswerOption]
    group: str


@dataclass(frozen=True)
class FoodItem:
    id: str
    name: str
    aliases: List[str]
    cuisine: str
    base: str
    spicy: int
    soup: int
    heaviness: int
    temperature: str
    diet: int
    solo: int
    group: int
    late_night: int
    min_party: int
    max_party: int
    description: str


CUISINES = ["kr", "cn", "jp", "western", "seasia"]
BASES = ["rice", "noodle", "bread_fastfood", "salad", "meat", "stew"]
TEMPERATURES = ["hot", "cold", "neutral"]


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_catalog() -> Tuple[List[FoodItem], List[Question]]:
    foods_path = SETTINGS.project_root / "data" / "foods.json"
    questions_path = SETTINGS.project_root / "data" / "questions.json"
    foods = [FoodItem(**row) for row in _load_json(foods_path)]
    questions = [
        Question(
            id=row["id"],
            text=row["text"],
            answers=[AnswerOption(**a) for a in row["answers"]],
            group=row["group"],
        )
        for row in _load_json(questions_path)
    ]
    return foods, questions


def build_feature_matrix(foods: List[FoodItem]) -> torch.Tensor:
    features: List[List[float]] = []
    for food in foods:
        row: List[float] = []
        row.extend([1.0 if food.cuisine == c else 0.0 for c in CUISINES])
        row.extend([1.0 if food.base == b else 0.0 for b in BASES])
        row.extend([1.0 if food.temperature == t else 0.0 for t in TEMPERATURES])
        row.extend(
            [
                food.spicy / 2.0,
                food.soup / 2.0,
                food.heaviness / 2.0,
                food.diet / 2.0,
                food.solo / 2.0,
                food.group / 2.0,
                food.late_night / 2.0,
                min(food.min_party, 4) / 4.0,
                min(food.max_party, 5) / 5.0,
            ]
        )
        features.append(row)
    return torch.tensor(features, dtype=torch.float32)


def answer_index_maps(questions: List[Question]) -> Dict[str, Dict[str, int]]:
    result: Dict[str, Dict[str, int]] = {}
    for q in questions:
        result[q.id] = {a.id: idx for idx, a in enumerate(q.answers)}
    return result


def soft_one_hot(size: int, idx: int, peak: float = 7.0, off: float = 1.0) -> List[float]:
    values = [off] * size
    values[idx] = peak
    return values


def normalize(values: List[float]) -> List[float]:
    total = sum(values)
    if total <= 0:
        return [1.0 / len(values)] * len(values)
    return [v / total for v in values]


def party_distribution(food: FoodItem) -> List[float]:
    answers = ["solo", "duo", "group"]
    weights = []
    for party in [1, 2, 4]:
        if food.min_party <= party <= food.max_party:
            weights.append(7.0)
        elif abs(party - food.min_party) == 1 or abs(party - food.max_party) == 1:
            weights.append(2.5)
        else:
            weights.append(0.5)
    return normalize(weights)


def diet_distribution(food: FoodItem) -> List[float]:
    if food.diet == 2:
        return normalize([7.0, 2.0, 0.5])
    if food.diet == 1:
        return normalize([2.0, 7.0, 2.0])
    return normalize([0.4, 2.0, 7.0])


def spicy_distribution(food: FoodItem) -> List[float]:
    mapping = {
        2: [7.0, 2.0, 0.5],
        1: [2.0, 7.0, 2.0],
        0: [0.5, 2.0, 7.0],
    }
    return normalize(mapping[food.spicy])


def soup_distribution(food: FoodItem) -> List[float]:
    mapping = {
        2: [7.0, 2.0, 0.5],
        1: [2.0, 7.0, 2.0],
        0: [0.5, 2.0, 7.0],
    }
    return normalize(mapping[food.soup])


def cuisine_distribution(food: FoodItem) -> List[float]:
    answers = ["kr", "cn", "jp", "western", "seasia", "any"]
    weights = []
    for a in answers[:-1]:
        weights.append(7.0 if food.cuisine == a else 0.4)
    weights.append(2.0)
    return normalize(weights)


def fullness_distribution(food: FoodItem) -> List[float]:
    mapping = {
        2: [0.5, 2.0, 7.0],
        1: [2.0, 7.0, 2.0],
        0: [7.0, 2.0, 0.5],
    }
    return normalize(mapping[food.heaviness])


def base_distribution(food: FoodItem) -> List[float]:
    answers = ["rice", "noodle", "bread_fastfood", "salad", "meat", "any"]
    weights = []
    for a in answers[:-1]:
        if food.base == "stew" and a == "rice":
            weights.append(3.0)
        else:
            weights.append(7.0 if food.base == a else 0.5)
    weights.append(2.0)
    return normalize(weights)


def temperature_distribution(food: FoodItem) -> List[float]:
    answers = ["hot", "cold", "any"]
    weights = []
    for a in answers[:-1]:
        weights.append(7.0 if food.temperature == a else 0.5)
    weights.append(2.0)
    return normalize(weights)


def seed_positive_counts(foods: List[FoodItem], questions: List[Question]) -> List[torch.Tensor]:
    counts: List[torch.Tensor] = []
    dispatch = {
        "q_party": party_distribution,
        "q_diet": diet_distribution,
        "q_spicy": spicy_distribution,
        "q_soup": soup_distribution,
        "q_cuisine": cuisine_distribution,
        "q_fullness": fullness_distribution,
        "q_base": base_distribution,
        "q_temp": temperature_distribution,
    }
    for q in questions:
        q_counts = []
        fn = dispatch[q.id]
        for food in foods:
            dist = fn(food)
            pseudo = torch.tensor([1.0 + 12.0 * p for p in dist], dtype=torch.float32)
            q_counts.append(pseudo)
        counts.append(torch.stack(q_counts, dim=0))
    return counts


def food_name_lookup(foods: List[FoodItem]) -> Dict[str, int]:
    lookup: Dict[str, int] = {}
    for idx, food in enumerate(foods):
        lookup[food.id] = idx
        lookup[food.name.lower()] = idx
        for alias in food.aliases:
            lookup[alias.lower()] = idx
    return lookup
