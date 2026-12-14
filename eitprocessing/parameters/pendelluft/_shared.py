from dataclasses import dataclass

from eitprocessing.datahandling.intervaldata import IntervalData
from eitprocessing.datahandling.pixelmap import PendelluftMap


@dataclass(frozen=True, kw_only=True)
class PendelluftResult:
    """Results from any of the pendelluft algorithms.

    - `mean_map`: PendelluftMap object with the mean pixel pendelluft values over all breaths
    - `mean_value`: mean total pendelluft value over all breaths
    - `breath_maps`: IntervalData with per-breath pixel pendelluft values
    - `breath_values`: per-breath total pendelluft value
    """

    mean_map: PendelluftMap
    mean_value: float
    breath_maps: IntervalData
    breath_values: IntervalData
