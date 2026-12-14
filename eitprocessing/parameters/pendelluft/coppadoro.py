import itertools
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from eitprocessing.datahandling.continuousdata import ContinuousData
from eitprocessing.datahandling.eitdata import EITData
from eitprocessing.datahandling.intervaldata import IntervalData
from eitprocessing.datahandling.pixelmap import PendelluftMap, SignedPendelluftMap
from eitprocessing.features.breath_detection import BreathDetection
from eitprocessing.features.pixel_breath import PixelBreath
from eitprocessing.parameters.pendelluft import PendelluftResult
from eitprocessing.parameters.tidal_impedance_variation import TIV
from eitprocessing.roi import get_geometric_mask
from eitprocessing.utils import make_capture

MIN_MEAN_PENDELLUFT_VALUE = 0.0
MAX_MEAN_PENDELLUFT_VALUE = 1.0


@dataclass(frozen=True)
class PendelluftCoppadoro:
    """Pendelluft calculation following Coppadoro et al.

    Implements an adaptation of the pendelluft calculation method described in Coppadoro et al.:
    https://doi.org/10.1186/s13613-020-00654-y.

    In short, the algorithm takes these steps:

    - find `T_0` as the minimum at the start of each breath;
    - for each pixel, find the minimum between two breath peaks as the pixel minimum;
    - per pixel, calculate the difference between the pixel minimum and the value at `T_0`;
    - for per-pixel pendelluft values, find whether the pixel minimum falls before (early) or after (late) `T_0`;
    - the total pendelluft value for each breath is the sum of the per-pixel differences, divided by the breath's TIV.

    """

    def apply(
        self,
        eit_data: EITData,
        breaths: IntervalData | None = None,
        captures: dict | None = None,
    ) -> PendelluftResult:
        """Calculate the pendelluft following Coppadoro et al.

        Args:
          eit_data (EITData): data to calculate the pendelluft values in.
          breaths (IntervalData): optional; pre-determined breaths; if not provided, breaths from pixel_breaths will
            be used or will be determined using `BreathDetection()`.
          captures (dict): Dictionary to store captures for visualization/debugging.

        Returns:
          PendelluftResult object.

        """
        capture = make_capture(captures)

        summed_impedance = eit_data.get_summed_impedance()

        if breaths is None:
            breaths = BreathDetection().find_breaths(summed_impedance)

        mask_shape = eit_data.pixel_impedance.shape[1:]
        rois = ["layer 1", "layer 2", "layer 3", "layer 4"]
        roi_masks = {key: get_geometric_mask(key, shape=mask_shape) for key in rois}
        roi_signals = {key: mask.apply(eit_data).get_summed_impedance() for key, mask in roi_masks.items()}

        reverse_impedance_change, valid_breaths = _compute_reverse_impedance_change(breaths, roi_signals)

        tiv_global_n = TIV().compute_continuous_parameter(
            summed_impedance,
            tiv_method="inspiratory",
            sequence=None,
            result_label="tiv_global_coppadoro",
            store=False,
        )

        pendelluft_values = np.array(reverse_impedance_change) / tiv_global_n.values[1:]
        mean_pendelluft_value = np.mean(pendelluft_values)

        pixelwise_ric, valid_breaths = _pixelwise_reverse_impedance_change(breaths, eit_data)
        mean_map = SignedPendelluftMap(np.mean([map_.values for map_ in pixelwise_ric], axis=0))

        return PendelluftResult(
            mean_value=mean_pendelluft_value,
            breath_values=IntervalData(
                label="pendelluft_coppadoro_values",
                name="Pendelluft values as determined by PendelluftCoppadoro",
                unit="",
                category="pendelluft",
                intervals=valid_breaths.intervals,
                values=pendelluft_values,
            ),
            breath_maps=IntervalData(
                label="pendelluft_coppadoro_values",
                name="Pendelluft maps as determined by PendelluftCoppadoro",
                unit="",
                category="pendelluft",
                intervals=valid_breaths.intervals,
                values=pixelwise_ric,
            ),
            mean_map=mean_map,
        )


def _compute_reverse_impedance_change(
    breaths: IntervalData, roi_signals: dict[str, ContinuousData]
) -> tuple[list[float], IntervalData]:
    """Compute pendelluft for multiple breaths (EMC preprocessing).

    Breaths without a matching breath in every ROI are left out.

    Returns:
        tuple: (pendelluft_values, valid_breaths), where `valid_breaths` is a boolean mask over `breaths` and
            `pendelluft_values` contains one value for each valid breath.
    """
    time = next(iter(roi_signals.values())).time

    middles = np.searchsorted(time, [b.middle_time for b in breaths.values])
    starts = np.searchsorted(time, [b.start_time for b in breaths.values])

    reverse_impedance_change = []
    for (a, _), (b, s) in itertools.pairwise(zip(middles, starts, strict=True)):
        breath_pendelluft = 0
        for signal in roi_signals.values():
            roi_t0_value = signal.values[s]
            roi_min_idx = np.argmin(signal.values[a:b]) + a
            roi_min_value = signal.values[roi_min_idx]
            roi_pendelluft = roi_t0_value - roi_min_value
            breath_pendelluft += roi_pendelluft
        reverse_impedance_change.append(breath_pendelluft)

    return reverse_impedance_change, breaths[1:]


def _pixelwise_reverse_impedance_change(breaths, eit_data):
    time = eit_data.time
    pixel_impedance = eit_data.pixel_impedance

    middles = np.searchsorted(time, [b.middle_time for b in breaths.values])
    starts = np.searchsorted(time, [b.start_time for b in breaths.values])

    maps = []
    for (a, _), (b, s) in itertools.pairwise(zip(middles, starts, strict=1)):
        window = pixel_impedance[a:b]
        nadirs_ = np.argmin(window, axis=0, keepdims=True)
        nadir_values_ = np.take_along_axis(window, nadirs_, axis=0)[0]
        values_ = pixel_impedance[s] - nadir_values_

        direction_ = np.sign(nadirs_[0] + a - s)
        map_ = direction_ * values_
        maps.append(SignedPendelluftMap(map_))

    return maps, breaths[1:]
