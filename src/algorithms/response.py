"""Políticas de renovação da população após uma mudança de mapa."""

from abc import ABC, abstractmethod
from fractions import Fraction
from typing import ClassVar


class ResponseStrategy(ABC):
    name: ClassVar[str]

    @abstractmethod
    def replacement_rate(self, impact: Fraction) -> Fraction:
        """Retorna a fração-alvo de novos indivíduos."""


class ContinuousResponse(ResponseStrategy):
    name = "continuous"

    def replacement_rate(self, impact: Fraction) -> Fraction:
        return Fraction(0)


class FixedRestart(ResponseStrategy):
    name = "fixed"

    def replacement_rate(self, impact: Fraction) -> Fraction:
        return Fraction(3, 10)


class AdaptiveRestart(ResponseStrategy):
    name = "adaptive"

    def replacement_rate(self, impact: Fraction) -> Fraction:
        return Fraction(1, 10) + impact / 2


STRATEGIES = {
    strategy.name: strategy for strategy in (ContinuousResponse, FixedRestart, AdaptiveRestart)
}


class CCMOResponse:
    name = "ccmo"


def parse_strategy(name: object) -> ResponseStrategy | CCMOResponse:
    if name == CCMOResponse.name:
        return CCMOResponse()
    if not isinstance(name, str) or name not in STRATEGIES:
        raise ValueError(f"algoritmo inválido: {name!r}. Use {', '.join((*STRATEGIES, CCMOResponse.name))}")
    return STRATEGIES[name]()
