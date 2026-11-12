"""Variantes como conjuntos de componentes: a ablação é aritmética de conjuntos."""

from __future__ import annotations

from saclab.config import Component

C = Component

FULL_METHOD: frozenset[Component] = frozenset(
    {C.LAYER_NORM, C.OFFLINE_DATA, C.RESETS, C.RESET_OFFLINE_STEPS, C.CURRICULUM}
)

PAPER_VARIANTS: dict[str, frozenset[Component]] = {
    "full": FULL_METHOD,                                            # (i)
    "no_resets": FULL_METHOD - {C.RESETS, C.RESET_OFFLINE_STEPS},   # (ii)
    "no_offline": FULL_METHOD - {C.OFFLINE_DATA},                   # (iii)
    "no_curriculum": FULL_METHOD - {C.CURRICULUM},                  # (iv)
    "no_offline_steps": FULL_METHOD - {C.RESET_OFFLINE_STEPS},      # (v)
    "sac": frozenset(),                                             # (vi)
}

EXTRA_VARIANTS: dict[str, frozenset[Component]] = {
    "no_layernorm": FULL_METHOD - {C.LAYER_NORM},
}

NAMED_VARIANTS = {**PAPER_VARIANTS, **EXTRA_VARIANTS}


def resolve_variant(name: str) -> frozenset[Component]:
    """Converte um nome em conjunto de componentes.

    Aceita nomes de NAMED_VARIANTS e expressões como "full-offline_data" ou "sac+resets+layer_norm".
    RESET_OFFLINE_STEPS sem RESETS é descartado: não existe burst sem reset.
    """
    tokens = name.replace("+", " + ").replace("-", " - ").split()
    if not tokens:
        raise ValueError("variante vazia")
    base, rest = tokens[0], tokens[1:]
    if base not in NAMED_VARIANTS:
        raise ValueError(f"variante base desconhecida '{base}'. Opções: {sorted(NAMED_VARIANTS)}")
    components = set(NAMED_VARIANTS[base])
    if len(rest) % 2:
        raise ValueError(f"expressão malformada: '{name}'")
    for op, token in zip(rest[::2], rest[1::2], strict=True):
        component = Component(token)
        if op == "+":
            components.add(component)
        else:
            components.discard(component)
    if C.RESETS not in components:
        components.discard(C.RESET_OFFLINE_STEPS)
    return frozenset(components)
