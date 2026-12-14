import sys
from dataclasses import dataclass

import numpy as np

from eitprocessing.datahandling.eitdata import EITData
from eitprocessing.datahandling.intervaldata import IntervalData
from eitprocessing.datahandling.pixelmap import PendelluftMap
from eitprocessing.features.breath_detection import BreathDetection
from eitprocessing.features.pixel_breath import PixelBreath
from eitprocessing.parameters.pendelluft import PendelluftResult
from eitprocessing.parameters.tidal_impedance_variation import TIV
from eitprocessing.utils import make_capture

MIN_MEAN_PENDELLUFT_VALUE = 0.0
MAX_MEAN_PENDELLUFT_VALUE = 1.0


@dataclass(frozen=True)
class PendelluftMenga:
    """Pendelluft calculation following Menga et al.

    Implements an adaptation of the pendelluft calculation method described in Menga et al.:
    https://doi.org/10.1164/rccm.202204-0629OC.

    In comparison to the originally described algorithm, this implementation is written for multiple consecutive
    breaths, compared to the single-breath algorithm described by Menga et al.

    In short, the algorithm takes these steps:

      - determine the pixel amplitude for each breath;
      - determine the pixel TIV for each breath;
      - for each breath and pixel, calculate the pendelluft value as the difference between the amplitude and TIV
        divided by the sum of all pixel amplitudes;
      - calculate the total pendelluft value per breath as the sum of all pixel values.

    """

    def apply(
        self,
        eit_data: EITData,
        breaths: IntervalData | None = None,
        pixel_breaths: IntervalData | None = None,
        captures: dict | None = None,
    ) -> PendelluftResult:
        """Calculate the pendelluft following Menga et al.

        Args:
          eit_data (EITData): data to calculate the pendelluft values in. breaths (IntervalData): optional;
          pre-determined breaths; if not provided, breaths from pixel_breaths will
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

        if pixel_breaths is not None:
            msg = "Providing your own pixel breaths is currently not implemented for this algorithm."
            raise NotImplementedError(msg)

        summed_impedance = eit_data.get_summed_impedance()

        tiv_i_n = TIV().compute_pixel_parameter(
            eit_data,
            summed_impedance,
            tiv_timing="continuous",
            result_label="tiv_i_n",
            tiv_method="inspiratory",
            sequence=None,
            store=False,
        )

        tiv_i_n = tiv_i_n.values

        # Calculate amplitude_i_n = impedance difference on pixel i at breath n
        #          between regional exp time point and regional insp time point
        amplitude_i_n = TIV(pixel_breath=PixelBreath(phase_correction_mode="phase shift")).compute_pixel_parameter(
            eit_data,
            summed_impedance,
            tiv_method="inspiratory",
            tiv_timing="pixel",
            result_label="amplitude_i_n",
            sequence=None,
            store=False,
        )

        amplitude_i_n = amplitude_i_n.values

        # Determine global breath timings for timing reference
        if breaths is None:
            bd = BreathDetection()
            breaths = bd.find_breaths(summed_impedance)

        # Calculate pendelluft = (sum(pixel_amplitude - pixel_tiv) / sum(pixel_amplitude)) for every breath
        pendelluft_n = np.full(len(amplitude_i_n), np.nan)
        pendelluft_i_n = [np.full_like(tiv, np.nan) for tiv in amplitude_i_n]

        for breath_idx, (pixel_amplitude, pixel_tiv) in enumerate(zip(amplitude_i_n, tiv_i_n, strict=True)):
            pendelluft_i_n[breath_idx] = (pixel_amplitude - pixel_tiv) / np.nansum(pixel_amplitude)
            pendelluft_n[breath_idx] = np.nansum(pendelluft_i_n[breath_idx])

        pendelluft_i_n = pendelluft_i_n[1:-1]
        pendelluft_n = pendelluft_n[1:-1]

        # calculate pendelluft mean
        pendelluft_mean = np.nanmean(pendelluft_n)

        pendelluft_i = np.nanmean(pendelluft_i_n, axis=0)

        capture("pendelluft_i", pendelluft_i)

        _check_output(pendelluft_mean)

        return PendelluftResult(
            mean_value=pendelluft_mean,
            breath_values=IntervalData(
                label="pendelluft_menga_values",
                name="Pendelluft values as determined by PendelluftMenga",
                unit="",
                category="pendelluft",
                intervals=breaths.intervals[1:-1],
                values=pendelluft_n,
            ),
            mean_map=PendelluftMap(pendelluft_i),
            breath_maps=IntervalData(
                label="pendelluft_menga_maps",
                name="Pendelluft maps as determined by PendelluftMenga",
                unit="",
                category="pendelluft",
                intervals=breaths.intervals[1:-1],
                values=tuple(PendelluftMap(m) for m in pendelluft_i_n),
            ),
        )


def _check_output(pendelluft_mean: float) -> None:
    if (pendelluft_mean < MIN_MEAN_PENDELLUFT_VALUE) or (pendelluft_mean > MAX_MEAN_PENDELLUFT_VALUE):
        msg = f"The mean pendelluft value ({pendelluft_mean}) is outside of the range of possible values."
        error = ValueError(msg)
        if sys.version_info >= (3, 11):
            error.add_note("This can indicate a problem with the input data or the algorithm itself.")
        raise error
