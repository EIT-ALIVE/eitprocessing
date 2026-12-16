import itertools
from dataclasses import dataclass

import numpy as np
from numpy import typing as npt

from eitprocessing.datahandling.continuousdata import ContinuousData
from eitprocessing.datahandling.eitdata import EITData
from eitprocessing.datahandling.intervaldata import IntervalData
from eitprocessing.datahandling.pixelmap import SignedPendelluftMap
from eitprocessing.features.breath_detection import BreathDetection
from eitprocessing.parameters.pendelluft import PendelluftResult
from eitprocessing.parameters.tidal_impedance_variation import TIV
from eitprocessing.roi import get_geometric_mask

MIN_NUMBER_OF_BREATHS = 2


@dataclass(frozen=True)
class PendelluftCoppadoro:
    """Pendelluft quantification following Coppadoro et al.

    Implements an adaptation of the pendelluft quantification method described in Coppadoro et al.:
    https://doi.org/10.1186/s13613-020-00654-y.

    In comparison to the originally described algorithm, this implementation differs in that:

      - pendelluft is calculated for each breath, whereas Coppadoro et al. first average 20-30 breaths into a single
        breath;
      - pendelluft is expressed as a fraction of the TIV, not in mL;
      - pendelluft is also calculated per pixel, whereas Coppadoro et al. only describes four layers (but shows
        per-pixel values).

    In short, the algorithm takes these steps:

    - find `T_0` as the minimum at the start of each breath;
    - calculate the total pendelluft:
        - divide the EIT image into four ventral-to-dorsal layers of equal height;
        - for each layer, find the minimum between two breath peaks as the layer minimum;
        - per layer, calculate the difference in impedance between the layer minimum and the value at `T_0`;
        - the total pendelluft value for each breath is the sum of the per-layer differences, divided by the breath's
          TIV;
    - calculate the pendelluft per pixel:
        - for each pixel, find the minimum between two breath peaks as the pixel minimum;
        - per pixel, calculate the difference between the pixel minimum and the value at `T_0`;
        - divide the per-pixel difference by the breath's TIV;
        - make the value negative if the pixel minimum falls before `T_0` (early inflation); values are positive if the
          pixel minimum falls after `T_0` (late inflation).

    There is no breath peak before the first breath, so the first breath is left out of the results.

    The per-pixel values do not add up to the total pendelluft value. Early and late pixels have opposite signs in the
    maps, and differences between pixels within a layer are not part of the total pendelluft value.

    """

    def apply(
        self,
        eit_data: EITData,
    ) -> PendelluftResult:
        """Calculate pendelluft following Coppadoro et al.

        Args:
          eit_data (EITData): data to calculate the pendelluft values in.

        Returns:
          PendelluftResult object.

        Raises:
          ValueError: if there are fewer than 2 breaths.
          ValueError: if the number of rows in the EIT data is not a multiple of four.

        """
        summed_impedance = eit_data.get_summed_impedance()

        breaths = BreathDetection().find_breaths(summed_impedance)
        if len(breaths) < MIN_NUMBER_OF_BREATHS:
            msg = f"Cannot calculate pendelluft with fewer than {MIN_NUMBER_OF_BREATHS} breaths."
            raise ValueError(msg)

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

        pixelwise_ric, _ = _pixelwise_reverse_impedance_change(breaths, eit_data)
        maps = tuple(
            SignedPendelluftMap(map_ / tiv)
            for map_, tiv in zip(pixelwise_ric, tiv_global_n.values[1:].tolist(), strict=True)
        )
        mean_map = SignedPendelluftMap(np.mean([map_.values for map_ in maps], axis=0))

        return PendelluftResult(
            mean_value=mean_pendelluft_value,
            breath_values=IntervalData(
                label="pendelluft_coppadoro_values",
                name="Pendelluft values per breath as determined by PendelluftCoppadoro",
                unit="",
                category="pendelluft",
                intervals=valid_breaths.intervals,
                values=pendelluft_values,
            ),
            breath_maps=IntervalData(
                label="pendelluft_coppadoro_maps",
                name="Pendelluft pixel maps as determined by PendelluftCoppadoro",
                unit="",
                category="pendelluft",
                intervals=valid_breaths.intervals,
                values=maps,
            ),
            mean_map=mean_map,
        )


def _compute_reverse_impedance_change(
    breaths: IntervalData, roi_signals: dict[str, ContinuousData]
) -> tuple[list[float], IntervalData]:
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


def _pixelwise_reverse_impedance_change(
    breaths: IntervalData, eit_data: EITData
) -> tuple[list[npt.NDArray], IntervalData]:
    time = eit_data.time
    pixel_impedance = eit_data.pixel_impedance

    middles = np.searchsorted(time, [b.middle_time for b in breaths.values])
    starts = np.searchsorted(time, [b.start_time for b in breaths.values])

    maps = []
    for (a, _), (b, s) in itertools.pairwise(zip(middles, starts, strict=True)):
        window = pixel_impedance[a:b]
        nadirs_ = np.argmin(window, axis=0, keepdims=True)
        nadir_values_ = np.take_along_axis(window, nadirs_, axis=0)[0]
        values_ = pixel_impedance[s] - nadir_values_

        direction_ = np.sign(nadirs_[0] + a - s)
        map_ = direction_ * values_
        maps.append(map_)

    return maps, breaths[1:]
