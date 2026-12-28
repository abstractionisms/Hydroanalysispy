"""One description per plot, used by the plot functions, composer, and dashboard."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Tuple


@dataclass(frozen=True)
class PlotSpec:
    """
    Everything the app needs to know about one plot.

    Attributes:
        key: Stable identifier used in configs and presets
        name: Name shown in the dashboard
        function: Called as ``function(ax, **data, config=...)``
        description: One-line explanation
        requires: Data keys the plot needs
        category: 'discharge', 'climate', 'stage', or 'reach'
        purposes: Dashboard purpose groups; the first available one lists it
        default_size: Figure size in inches
        min_years: Years of discharge needed before the plot says anything
    """

    key: str
    name: str
    function: Callable
    description: str
    requires: Tuple[str, ...]
    category: str
    purposes: Tuple[str, ...]
    default_size: Tuple[float, float] = (10, 6)
    min_years: int = 1


def index_specs(specs: Iterable[PlotSpec]) -> Dict[str, PlotSpec]:
    """Index specs by key, rejecting duplicates."""
    indexed: Dict[str, PlotSpec] = {}
    for spec in specs:
        if spec.key in indexed:
            raise ValueError(f"Duplicate plot key: {spec.key}")
        indexed[spec.key] = spec
    return indexed


def as_legacy_dict(specs: Dict[str, PlotSpec]) -> Dict[str, Dict[str, Any]]:
    """The dict-of-dicts shape that existing AVAILABLE_PLOTS callers expect."""
    return {
        key: {
            'function': spec.function,
            'description': spec.description,
            'requires': list(spec.requires),
            'default_size': spec.default_size,
        }
        for key, spec in specs.items()
    }


def keys_in_category(specs: Dict[str, PlotSpec], category: str) -> List[str]:
    """Plot keys in one category, in registry order."""
    return [key for key, spec in specs.items() if spec.category == category]
