from dataclasses import dataclass

from eitprocessing.datahandling.intervaldata import IntervalData
from eitprocessing.datahandling.pixelmap import PendelluftMap, SignedPendelluftMap


@dataclass(frozen=True, kw_only=True)
class PendelluftResult:
    """Results from any of the pendelluft algorithms.

    - `mean_map`: PendelluftMap or SignedPendelluftMap with the pixel pendelluft values over all breaths, or None if
      missing
    - `mean_value`: mean total pendelluft value over all breaths
    - `breath_maps`: IntervalData with a PendelluftMap or SignedPendelluftMap with pixel pendelluft values for each
      breath, or None if missing
    - `breath_values`: IntervalData with the total pendelluft value for each breath

    How the pixel values relate to the total pendelluft value differs between methods.
    """

    mean_map: PendelluftMap | SignedPendelluftMap | None = None
    mean_value: float
    breath_maps: IntervalData | None = None
    breath_values: IntervalData
