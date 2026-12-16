from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice

from .dataset import Dataset, Request


TOP_K = 10
CANDIDATE_LIMIT = 100


@dataclass
class Prediction:
    candidates: list[int]
    items: list[int]


class Policy(ABC):
    @abstractmethod
    def prepare(self, dataset: Dataset) -> None:
        """Один раз подготовить данные политики для всей пачки запросов."""

    @abstractmethod
    def generate_candidates(self, request: Request) -> Iterable[int]:
        """Предложить ID объявлений в порядке приоритета отбора."""

    @abstractmethod
    def rank(self, request: Request, candidates: Iterable[int]) -> Iterable[int]:
        """Упорядочить переданных допустимых кандидатов по релевантности."""

    def predict(self, request: Request, dataset: Dataset) -> Prediction:
        proposed = self.generate_candidates(request)
        candidates = list(islice(dataset.eligible(request, proposed), CANDIDATE_LIMIT))
        items = list(islice(self.rank(request, iter(candidates)), TOP_K))
        return Prediction(candidates, items)

    def recommend(self, request: Request, dataset: Dataset) -> list[int]:
        return self.predict(request, dataset).items
