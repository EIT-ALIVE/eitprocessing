import sys
from dataclasses import dataclass

import numpy as np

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


def _check_number_of_breaths(breaths: IntervalData, min_number: int) -> None:
    """Raise a ValueError if there are fewer than `min_number` breaths."""
    if len(breaths) < min_number:
        msg = f"Cannot calculate pendelluft with fewer than {min_number} breaths."
        raise ValueError(msg)


def _check_output(pendelluft_mean: float, min_value: float, max_value: float | None) -> None:
    """Raise a ValueError if the mean pendelluft value is outside the range of possible values.

    Args:
        pendelluft_mean (float): mean pendelluft value.
        min_value (float): lowest possible value.
        max_value (float | None): highest possible value, or None if there is no upper limit.
    """
    if (pendelluft_mean < min_value) or (max_value is not None and pendelluft_mean > max_value):
        msg = f"The mean pendelluft value ({pendelluft_mean}) is outside of the range of possible values."
        error = ValueError(msg)
        if sys.version_info >= (3, 11):
            error.add_note("This can indicate a problem with the input data or the algorithm itself.")
        raise error


def _make_result(
    *,
    mean_value: float,
    per_breath: np.ndarray,
    intervals: list,
    label: str,
    class_name: str,
    per_pixel: np.ndarray | None = None,
    per_pixel_per_breath: np.ndarray | list[np.ndarray] | None = None,
    map_type: type[PendelluftMap | SignedPendelluftMap] = PendelluftMap,
) -> PendelluftResult:
    """Collect the pendelluft values and maps in a PendelluftResult.

    Args:
        mean_value (float): mean pendelluft value.
        per_breath (np.ndarray): (num_breaths,) pendelluft value per breath.
        intervals (list): intervals of the breaths.
        label (str): short name of the method, used in the labels.
        class_name (str): name of the class, used in the names.
        per_pixel (np.ndarray | None): (rows, cols) mean pendelluft map, or None if the method has no maps.
        per_pixel_per_breath (np.ndarray | list[np.ndarray] | None): (num_breaths, rows, cols) pendelluft map per
            breath, or None if the method has no maps.
        map_type (type): pixel map class of the maps.

    Returns:
        PendelluftResult object.
    """
    breath_values = IntervalData(
        label=f"pendelluft_{label}_values",
        name=f"Pendelluft values per breath as determined by {class_name}",
        unit="",
        category="pendelluft",
        intervals=intervals,
        values=per_breath,
    )
    if per_pixel is None or per_pixel_per_breath is None:
        return PendelluftResult(mean_value=mean_value, breath_values=breath_values)

    return PendelluftResult(
        mean_value=mean_value,
        breath_values=breath_values,
        mean_map=map_type(per_pixel),
        breath_maps=IntervalData(
            label=f"pendelluft_{label}_maps",
            name=f"Pendelluft pixel maps as determined by {class_name}",
            unit="",
            category="pendelluft",
            intervals=intervals,
            values=tuple(map_type(m) for m in per_pixel_per_breath),
        ),
    )
