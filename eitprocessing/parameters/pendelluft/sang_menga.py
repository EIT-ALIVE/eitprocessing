from dataclasses import dataclass

import numpy as np

from eitprocessing.datahandling.eitdata import EITData
from eitprocessing.datahandling.intervaldata import IntervalData
from eitprocessing.features.breath_detection import BreathDetection
from eitprocessing.features.pixel_breath import PixelBreath
from eitprocessing.parameters.pendelluft import PendelluftResult
from eitprocessing.parameters.pendelluft._shared import _check_number_of_breaths, _check_output, _make_result
from eitprocessing.parameters.tidal_impedance_variation import TIV

MIN_MEAN_PENDELLUFT_VALUE = 0.0
MAX_MEAN_MENGA_VALUE = 1.0
MIN_NUMBER_OF_BREATHS = 3


@dataclass(frozen=True)
class PendelluftSang:
    """Pendelluft quantification following Sang et al.

    Implements an adaptation of the pendelluft quantification method described in Sang et al.:
    https://doi.org/10.21037/atm-20-4182.

    In short, the algorithm takes these steps:

      - determine the pixel amplitude for each breath;
      - determine the pixel TIV for each breath;
      - for each breath and pixel, calculate the pendelluft value as the difference between the amplitude and TIV
        divided by the sum of all pixel TIVs;
      - calculate the total pendelluft value per breath as the sum of all pixel values.

    Pixel breaths can't be determined for the first and last breath, so these are left out of the results.

    """

    def apply(
        self,
        eit_data: EITData,
        breaths: IntervalData | None = None,
        pixel_breaths: IntervalData | None = None,
    ) -> PendelluftResult:
        """Calculate the pendelluft following Sang et al.

        Args:
          eit_data (EITData): data to calculate the pendelluft values in.
          breaths (IntervalData): not implemented; breaths are always determined using `BreathDetection()`.
          pixel_breaths (IntervalData): not implemented; pixel breaths are always determined using `PixelBreath()`.

        Returns:
          PendelluftResult object.

        Raises:
          NotImplementedError: if `breaths` or `pixel_breaths` is provided.
          ValueError: if there are fewer than 3 breaths.
          ValueError: if the resulting mean pendelluft value is negative, which is outside of the range of possible
            values; this indicates a problem with the input data or the algorithm itself. There is no upper limit,
            since the sum of the pixel amplitudes can be more than twice the sum of the pixel TIVs.

        """
        if breaths is not None:
            msg = "Providing your own breaths is currently not implemented for this algorithm."
            raise NotImplementedError(msg)

        if pixel_breaths is not None:
            msg = "Providing your own pixel breaths is currently not implemented for this algorithm."
            raise NotImplementedError(msg)

        summed_impedance = eit_data.get_summed_impedance()

        # Determine global breath timings for timing reference
        breaths = BreathDetection().find_breaths(summed_impedance)
        _check_number_of_breaths(breaths, MIN_NUMBER_OF_BREATHS)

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
        #          between pixel start and end of inspiration.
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

        # Calculate pendelluft = (sum(pixel_amplitude - pixel_tiv) / sum(pixel_tiv)) for every breath
        pendelluft_n = np.full(len(amplitude_i_n), np.nan)
        pendelluft_i_n = [np.full_like(tiv, np.nan) for tiv in amplitude_i_n]

        for breath_idx, (pixel_amplitude, pixel_tiv) in enumerate(zip(amplitude_i_n, tiv_i_n, strict=True)):
            pendelluft_i_n[breath_idx] = (pixel_amplitude - pixel_tiv) / np.nansum(pixel_tiv)
            pendelluft_n[breath_idx] = np.nansum(pendelluft_i_n[breath_idx])

        pendelluft_i_n = pendelluft_i_n[1:-1]
        pendelluft_n = pendelluft_n[1:-1]

        # calculate pendelluft mean
        pendelluft_mean = np.nanmean(pendelluft_n)

        pendelluft_i = np.nanmean(pendelluft_i_n, axis=0)

        _check_output(pendelluft_mean, MIN_MEAN_PENDELLUFT_VALUE, max_value=None)

        return _make_result(
            mean_value=pendelluft_mean,
            per_breath=pendelluft_n,
            intervals=breaths.intervals[1:-1],
            label="sang",
            class_name="PendelluftSang",
            per_pixel=pendelluft_i,
            per_pixel_per_breath=pendelluft_i_n,
        )


@dataclass(frozen=True)
class PendelluftMenga:
    """Pendelluft quantification following Menga et al.

    Implements an adaptation of the pendelluft quantification method described in Menga et al.:
    https://doi.org/10.1164/rccm.202204-0629OC.

    In comparison to the originally described algorithm, this implementation calculates pendelluft for multiple
    consecutive breaths and averages the results, whereas Menga et al. first average multiple breaths into a single
    breath, and calculate pendelluft for that breath. Moreover, Menga et al. use the esophageal pressure signal for
    identification of breaths, whereas this implementation uses BreathDetection on the EIT signal. Providing your own
    breaths is currently not implemented for this algorithm.

    In short, the algorithm takes these steps:

      - determine the pixel amplitude for each breath;
      - determine the pixel TIV for each breath;
      - for each breath and pixel, calculate the pendelluft value as the difference between the amplitude and TIV
        divided by the sum of all pixel amplitudes;
      - calculate the total pendelluft value per breath as the sum of all pixel values.

    Pixel breaths can't be determined for the first and last breath, so these are left out of the results.

    """

    def apply(
        self,
        eit_data: EITData,
        breaths: IntervalData | None = None,
        pixel_breaths: IntervalData | None = None,
    ) -> PendelluftResult:
        """Calculate the pendelluft following Menga et al.

        Args:
          eit_data (EITData): data to calculate the pendelluft values in.
          breaths (IntervalData): not implemented; breaths are always determined using `BreathDetection()`.
          pixel_breaths (IntervalData): not implemented; pixel breaths are always determined using `PixelBreath()`.

        Returns:
          PendelluftResult object.

        Raises:
          NotImplementedError: if `breaths` or `pixel_breaths` is provided.
          ValueError: if there are fewer than 3 breaths.
          ValueError: if the resulting mean pendelluft value is outside the range (0.0, 1.0), which is outside of the
            range of possible values; this indicates a problem with the input data or the algorithm itself.

        """
        if breaths is not None:
            msg = "Providing your own breaths is currently not implemented for this algorithm."
            raise NotImplementedError(msg)

        if pixel_breaths is not None:
            msg = "Providing your own pixel breaths is currently not implemented for this algorithm."
            raise NotImplementedError(msg)

        summed_impedance = eit_data.get_summed_impedance()

        # Determine global breath timings for timing reference
        breaths = BreathDetection().find_breaths(summed_impedance)
        _check_number_of_breaths(breaths, MIN_NUMBER_OF_BREATHS)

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
        #          between pixel start and end of inspiration.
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

        _check_output(pendelluft_mean, MIN_MEAN_PENDELLUFT_VALUE, MAX_MEAN_MENGA_VALUE)

        return _make_result(
            mean_value=pendelluft_mean,
            per_breath=pendelluft_n,
            intervals=breaths.intervals[1:-1],
            label="menga",
            class_name="PendelluftMenga",
            per_pixel=pendelluft_i,
            per_pixel_per_breath=pendelluft_i_n,
        )
