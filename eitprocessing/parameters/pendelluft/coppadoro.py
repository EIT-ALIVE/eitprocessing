import itertools
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from eitprocessing.datahandling.continuousdata import ContinuousData
from eitprocessing.datahandling.eitdata import EITData
from eitprocessing.datahandling.intervaldata import IntervalData
from eitprocessing.datahandling.pixelmap import PendelluftMap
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
    https://doi.org/10.21037/atm-20-4182.

    In short, the algorithm takes these steps:

      - determine the pixel amplitude for each breath;
      - determine the pixel TIV for each breath;
      - for each breath and pixel, calculate the pendelluft value as the difference between the amplitude and TIV
        divided by the sum of all pixel TIVs;
      - calculate the total pendelluft value per breath as the sum of all pixel values.

    """

    def apply(
        self,
        eit_data: EITData,
        breaths: IntervalData | None = None,
        pixel_breaths: IntervalData | None = None,
        captures: dict | None = None,
    ) -> PendelluftResult:
        """Calculate the pendelluft following Coppadoro et al.

        Args:
          eit_data (EITData): data to calculate the pendelluft values in.
          breaths (IntervalData): optional; pre-determined breaths; if not provided, breaths from pixel_breaths will
            be used or will be determined using `BreathDetection()`.
          pixel_breaths (IntervalData): optional; pre-determined pixel-breaths; if not provided, will be determined
            using `PixelBreath()`.
          captures (dict): Dictionary to store captures for visualization/debugging.

        Returns:
          PendelluftResult object.

        Raises:
          ValueError: if the resulting mean pendelluft value is outside the range (0.0, 1.0), which is outside of the
            range of possible values; this indicates a problem with the input data or the algorithm itself.

        """
        capture = make_capture(captures)

        summed_impedance = eit_data.get_summed_impedance()

        if breaths is None:
            breaths = BreathDetection().find_breaths(summed_impedance)

        mask_shape = eit_data.pixel_impedance.shape[1:]
        rois = ["ventral", "dorsal"]
        roi_masks = {key: get_geometric_mask(key, shape=mask_shape) for key in rois}
        roi_signals = {key: mask.apply(eit_data).get_summed_impedance() for key, mask in roi_masks.items()}

        pendelluft_values = _compute_pendelluft_multi_breath(breaths, roi_signals, captures)

        tiv_global_n = TIV().compute_continuous_parameter(
            summed_impedance,
            tiv_method="inspiratory",
            sequence=None,
            result_label="tiv_global_coppadoro",
            store=False,
        )

        pendelluft_values = np.array(pendelluft_values) / tiv_global_n.values
        mean_pendelluft_value = np.mean(pendelluft_values)

        # _check_output(mean_pendelluft_value)

        return PendelluftResult(
            mean_value=mean_pendelluft_value,
            breath_values=IntervalData(
                label="pendelluft_coppadoro_values",
                name="Pendelluft values as determined by PendelluftSang",
                unit="",
                category="pendelluft",
                intervals=breaths.intervals,
                values=pendelluft_values,
            ),
        )


def _compute_pendelluft_multi_breath(
    breaths: IntervalData, roi_signals: dict[str, ContinuousData], captures: dict[str, Any]
) -> list[float]:
    """Compute pendelluft for multiple breaths (EMC preprocessing)."""
    capture = make_capture(captures)

    breath_detection = BreathDetection()
    time = next(iter(roi_signals.values())).time

    start_times = [b.start_time for b in breaths.values]

    continuous_start_indices = np.searchsorted(time, start_times).tolist()

    roi_start_indices_ = {}
    candidate_roi_breaths = {}
    valid_roi_breaths = {}

    breath_middle_times = [b.middle_time for b in breaths.values]

    for roi_label, signal in roi_signals.items():
        valid_roi_breaths[roi_label] = [None] * len(breaths)
        roi_breaths = breath_detection.find_breaths(signal)
        indices = np.searchsorted(breath_middle_times, [b.start_time for b in roi_breaths.values])
        for idx, roi_breath in zip(indices, roi_breaths.values, strict=True):
            if 0 < idx < len(breaths):
                valid_roi_breaths[roi_label][idx] = roi_breath

    valid_breaths = [
        all(roi_breath is not None for roi_breath in pair) for pair in zip(*valid_roi_breaths.values(), strict=True)
    ]
    breaths = breaths[valid_breaths]
    roi_breaths = {key: np.array(value)[valid_breaths] for key, value in valid_roi_breaths.items()}

    roi_start_indices_ = {}
    for roi_label, values in valid_roi_breaths.items():
        roi_start_indices_[roi_label] = np.searchsorted(time, [breath.start_time for breath, _ in values])
    # prepare containers for per-breath ROI min indices and pendelluft-values
    pendelluft_values = []
    per_roi_min_before_indices = defaultdict(list)
    per_roi_min_after_indices = defaultdict(list)

    for breath_idx, cont_idx in enumerate(continuous_start_indices):
        early_contributions = defaultdict(lambda: 0.0)
        late_contributions = defaultdict(lambda: 0.0)
        for roi_label, signal in roi_signals.items():
            roi_start_indices = roi_start_indices_[roi_label]

            roi_idx = int(roi_start_indices[breath_idx]) if breath_idx < len(roi_start_indices) else cont_idx

            value_at_t0 = signal.values[cont_idx]
            min_before_t0 = signal.values[min(roi_idx, cont_idx)]
            min_after_t0 = signal.values[max(roi_idx, cont_idx)]

            early_contributions[roi_label] += float(max(value_at_t0 - min_before_t0, 0.0))
            late_contributions[roi_label] += float(max(value_at_t0 - min_after_t0, 0.0))

            # record indices for plotting
            per_roi_min_before_indices[roi_label].append(min(roi_idx, cont_idx))
            per_roi_min_after_indices[roi_label].append(max(roi_idx, cont_idx))

        ventral_directed = early_contributions["ventral"] + late_contributions["dorsal"]
        dorsal_directed = early_contributions["dorsal"] + late_contributions["ventral"]
        pendelluft_values.append(ventral_directed + dorsal_directed)

    # capture multi-breath results for plotting/debugging
    capture("continuous_start_indices", continuous_start_indices)
    capture("per_roi_min_before_indices", per_roi_min_before_indices)
    capture("per_roi_min_after_indices", per_roi_min_after_indices)

    return pendelluft_values
