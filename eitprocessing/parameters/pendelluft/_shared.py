from dataclasses import dataclass

from eitprocessing.datahandling.intervaldata import IntervalData
from eitprocessing.datahandling.pixelmap import PendelluftMap


@dataclass(frozen=True, kw_only=True)
class PendelluftResult:
    """Results from any of the pendelluft algorithms.

    - `mean_map`: PendelluftMap object with the mean pixel pendelluft values over all breaths
    - `mean_value`: mean total pendelluft value over all breaths
    - `breath_maps`: per-breath pendelluft maps
    - `breath_values`: per-breath total pendelluft value
    """

    mean_map: PendelluftMap | None = None
    mean_value: float
    breath_maps: IntervalData | None = None
    breath_values: IntervalData
