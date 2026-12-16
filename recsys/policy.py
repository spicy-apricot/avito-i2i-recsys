from abc import ABC, abstractmethod
from collections.abc import Iterable
from itertools import islice

from .dataset import Dataset, Request


TOP_K = 10


class Policy(ABC):
    @abstractmethod
    def prepare(self, dataset: Dataset) -> None:
        """Один раз подготовить данные политики для всей пачки запросов."""

    @abstractmethod
    def generate_candidates(self, request: Request) -> Iterable[int]:
        """Предложить ID объявлений для этого запроса."""

    @abstractmethod
    def rank(self, request: Request, candidates: Iterable[int]) -> Iterable[int]:
        """Упорядочить переданных допустимых кандидатов по релевантности."""

    def recommend(self, request: Request, dataset: Dataset) -> list[int]:
        candidates = self.generate_candidates(request)
        eligible = dataset.eligible(request, candidates)
        return list(islice(self.rank(request, eligible), TOP_K))
