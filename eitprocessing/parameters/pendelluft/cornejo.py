import itertools
import sys
from dataclasses import dataclass

import numpy as np
from numpy import typing as npt

from eitprocessing.datahandling.eitdata import EITData
from eitprocessing.datahandling.intervaldata import IntervalData
from eitprocessing.features.breath_detection import BreathDetection
from eitprocessing.parameters.pendelluft import PendelluftResult
from eitprocessing.roi import REGION_LABELS, PixelMask, get_geometric_mask

MIN_MEAN_PENDELLUFT_VALUE = -1.0
MAX_MEAN_PENDELLUFT_VALUE = 0.0
MIN_NUMBER_OF_BREATHS = 3


@dataclass(frozen=True)
class PendelluftCornejo:
    """Pendelluft quantification following Cornejo et al.

    Implements an adaptation of the pendelluft quantification method described in Cornejo et al.:
    https://doi.org/10.1038/s41598-022-24412-1.

    In comparison to the originally described algorithm, this implementation differs in that:

      - breaths are detected in the global signal, and the start and end of inspiration are then looked up in the most
        dependent region (default: layer 4); Cornejo et al. detect breaths directly in the most dependent layer, and
        only include spontaneous breaths of 1 to 6 seconds;
      - the data is not detrended; Cornejo et al. subtract a 30-second moving average.

    In short, the algorithm takes these steps:

    - divide the EIT image into a dependent and non-dependent region, and a region where breaths are detected;
    - for each breath:
        - find the start of inspiration as the minimum of the breath detection region (defaults to layer 4) between the
          end of inspiration of the previous and current global breath;
        - find the end of inspiration as the maximum of the breath detection region between the start of this and the
          next breath;
        - normalize the nondependent and the dependent regions to a range of 0 to 1 over the whole breath, from the
          start of inspiration to the start of the next breath;
        - subtract the normalized dependent from the normalized nondependent signal, and set positive differences to 0;
        - the pendelluft value is the mean of these differences during inspiration.

    Pendelluft values are negative, as in Cornejo et al.: a value of -0.2 means that the nondependent region lags behind
    the dependent region by, on average, 20% of the normalized tidal volume during inspiration. Values range from -1 to
    0.

    This method does not calculate pendelluft per pixel, so the result has no pixel maps.

    There is no end of inspiration before the first breath, and no start of inspiration after the last breath, so the
    first and last breath are left out of the results.

    Args:
      dependent_region: Optional. One of the labels supported by `get_geometric_mask` or a PixelMask matching the
          dimensions of the EIT data. Defaults to "dorsal".
      nondependent_region: Optional. One of the labels supported by `get_geometric_mask` or a PixelMask matching the
          dimensions of the EIT data. Defaults to "ventral".
      breath_detection_region: Optional. One of the labels supported by `get_geometric_mask` or a PixelMask matching the
          dimensions of the EIT data. Defaults to "layer 4".
    """

    dependent_region: REGION_LABELS | PixelMask = "dorsal"
    nondependent_region: REGION_LABELS | PixelMask = "ventral"
    breath_detection_region: REGION_LABELS | PixelMask = "layer 4"

    def apply(self, eit_data: EITData) -> PendelluftResult:
        """Calculate pendelluft following Cornejo et al.

        Args:
          eit_data (EITData): data to calculate the pendelluft values in.

        Returns:
          PendelluftResult object, without pixel maps.

        Raises:
          ValueError: if there are fewer than 3 breaths.
          ValueError: if no geometric mask can be created for the provided data.
          ValueError: if the mask is the wrong shape, or the region name is unknown.
          TypeError: if any of the provided regions is not a string or PixelMask.
          ValueError: if the mean pendelluft value is outside the range of possible values.
        """
        breaths = BreathDetection().find_breaths(eit_data.get_summed_impedance())
        if len(breaths) < MIN_NUMBER_OF_BREATHS:
            msg = f"Cannot calculate pendelluft with fewer than {MIN_NUMBER_OF_BREATHS} breaths."
            raise ValueError(msg)

        shape = eit_data.pixel_impedance.shape[1:]
        roi_regions = {
            "dependent": _get_mask(self.dependent_region, shape=shape),
            "nondependent": _get_mask(self.nondependent_region, shape=shape),
            "breath_detection": _get_mask(self.breath_detection_region, shape=shape),
        }
        roi_signals = {label: mask.apply(eit_data).get_summed_impedance().values for label, mask in roi_regions.items()}

        # Detection breaths match the global breaths, excluding the first and last breath
        detection_region = roi_signals["breath_detection"]
        global_middles = np.searchsorted(eit_data.time, [breath.middle_time for breath in breaths.values])
        detection_region_starts = np.array(
            [np.argmin(detection_region[a:b]) + a for a, b in itertools.pairwise(global_middles)]
        )
        detection_region_middles = np.array(
            [np.argmax(detection_region[s:e]) + s for s, e in itertools.pairwise(detection_region_starts)]
        )

        # Normalize over the whole breath, but only average the differences during inspiration
        pendelluft_values = []
        for start, middle, end in zip(
            detection_region_starts[:-1], detection_region_middles, detection_region_starts[1:], strict=True
        ):
            nondependent_region = _normalize(roi_signals["nondependent"][start : end + 1])
            dependent_region = _normalize(roi_signals["dependent"][start : end + 1])
            pendelluft_values.append(
                np.mean(
                    np.clip(
                        nondependent_region[: middle - start + 1] - dependent_region[: middle - start + 1],
                        a_min=None,
                        a_max=0,
                    )
                )
            )

        pendelluft_values = np.array(pendelluft_values)
        mean_pendelluft_value = np.mean(pendelluft_values)
        _check_output(mean_pendelluft_value)

        return PendelluftResult(
            mean_value=mean_pendelluft_value,
            breath_values=IntervalData(
                label="pendelluft_cornejo_values",
                name="Pendelluft values per breath as determined by PendelluftCornejo",
                unit="",
                category="pendelluft",
                intervals=breaths.intervals[1:-1],
                values=pendelluft_values,
            ),
        )


def _normalize(signal: npt.NDArray) -> npt.NDArray:
    return (signal - (min_ := np.nanmin(signal))) / (np.nanmax(signal) - min_)


def _check_output(pendelluft_mean: float) -> None:
    if (pendelluft_mean < MIN_MEAN_PENDELLUFT_VALUE) or (pendelluft_mean > MAX_MEAN_PENDELLUFT_VALUE):
        msg = f"The mean pendelluft value ({pendelluft_mean}) is outside of the range of possible values."
        error = ValueError(msg)
        if sys.version_info >= (3, 11):
            error.add_note("This can indicate a problem with the input data or the algorithm itself.")
        raise error


def _get_mask(mask: REGION_LABELS | PixelMask, shape: tuple[int, int]) -> PixelMask:
    if isinstance(mask, PixelMask):
        if mask.shape != shape:
            msg = f"The shape of the mask {mask.shape} does not match the shape of an EIT frame {shape}."
            raise ValueError(msg)
        return mask
    if isinstance(mask, str):
        return get_geometric_mask(mask, shape=shape)

    msg = f"The provided region should be a string or PixelMask, not {type(mask)}."
    raise TypeError(msg)
