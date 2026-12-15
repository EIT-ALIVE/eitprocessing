import sys
from dataclasses import dataclass

import numpy as np

from eitprocessing.datahandling.breath import Breath
from eitprocessing.datahandling.eitdata import EITData
from eitprocessing.datahandling.intervaldata import IntervalData
from eitprocessing.datahandling.pixelmap import PendelluftMap
from eitprocessing.features import breath_detection
from eitprocessing.features.pixel_breath import PixelBreath
from eitprocessing.parameters.pendelluft import PendelluftResult
from eitprocessing.utils import make_capture

MIN_MEAN_PENDELLUFT_VALUE = 0.0
MAX_MEAN_PENDELLUFT_VALUE = 0.5
DEFAULT_EARLY_PENDELLUFT_PERCENTILE = 5.0
MIN_NUMBER_OF_BREATHS = 3


@dataclass(frozen=True)
class PendelluftAdler:
    """Pendelluft quantification following Adler et al.

    Implements an adaptation of the pendelluft quantification method described in Adler et al. on pendelluft:
    https://doi.org/10.1088/1361-6579/ad7fca

    In comparison to the originally described algorithm, this implementation differs in the way that the start of
    inspiration (t_start) is determined. Adler et al. describe t_start should be moved to 'an earlier point to precede
    all pendelluft-related ∆Z based on pixel waveforms'. To prevent outliers or badly filtered pixels from moving
    t_start to a much too early point, this implementation determines t_start as the time at which the first n percent
    (default: 5%) of pixels have started inflation. This value is set by `early_pendelluft_percentile`.

    In short, the algorithm takes these steps:

      - find the start of inspiration in each pixel;
      - per breath, find the time at which at least a percentage of pixels (set by `early_pendelluft_percentile`) have
        started inflation (t_start);
      - calculate the pixel-wise decrease of impedance (by integrating the negative part of the impedance change) during
        inspiration;
      - calculate the pixel-wise increase of impedance (by integrating the positive part of the impedance change) during
        inspiration;
      - calculate pixel-wise pendelluft as the ratio between the decrease in impedance and the total change in
        impedance during inspiration;
      - calculate the total pendelluft value as the ratio between the summed decrease in impedance and the summed total
        change in impedance during inspiration.

    Pixel breaths can't be determined for the first and last breath, so these are left out of the results.

    The mean pendelluft map is not the mean of the pendelluft maps per breath. Instead, the decrease and increase of
    impedance are averaged over all breaths, after which the ratio is calculated. Because pendelluft is a ratio, the
    pixel values do not add up to the total pendelluft value.

    Args:
      early_pendelluft_percentile (float): the percentage of pixels that have started inflation at t_start
    """

    early_pendelluft_percentile: float = DEFAULT_EARLY_PENDELLUFT_PERCENTILE

    def apply(
        self,
        eit_data: EITData,
        breaths: IntervalData | None = None,
        pixel_breaths: IntervalData | None = None,
        captures: dict | None = None,
    ) -> PendelluftResult:
        """Calculate pendelluft (FRIC) following Adler et al.

        Args:
          eit_data (EITData): data to calculate the pendelluft values in.
          breaths (IntervalData): optional; pre-determined breaths; if not provided, breaths from pixel_breaths will
            be used or will be determined using `BreathDetection()`. The breaths should match the pixel breaths.
          pixel_breaths (IntervalData): optional; pre-determined pixel-breaths; if not provided, will be determined
            using `PixelBreath()`.
          captures (dict): Dictionary to store captures for visualization/debugging.

        Returns:
          PendelluftResult object.

        Raises:
          ValueError: if the number of breaths and pixel breaths do not match.
          ValueError: if there are fewer than 3 breaths.
          ValueError: if the resulting mean pendelluft value is outside the range (0.0, 0.5), which is outside of the
            range of possible values; this indicates a problem with the input data or the algorithm itself.
        """
        capture = make_capture(captures)

        pixel_impedance = eit_data.pixel_impedance
        summed_impedance = eit_data.get_summed_impedance()

        # Summed breaths
        if breaths is None and pixel_breaths is None:
            bd = breath_detection.BreathDetection()
            summed_breaths = bd.find_breaths(summed_impedance)
        elif breaths is None and pixel_breaths is not None:
            summed_breaths = pixel_breaths
        else:
            summed_breaths = breaths

        if len(summed_breaths) < MIN_NUMBER_OF_BREATHS:
            msg = f"Cannot calculate pendelluft with fewer than {MIN_NUMBER_OF_BREATHS} breaths."
            raise ValueError(msg)

        # Pixel breaths
        if pixel_breaths is None:
            pb = PixelBreath(phase_correction_mode="phase shift")
            pixel_breaths = pb.find_pixel_breaths(
                eit_data,
                summed_impedance,
                result_label="pixel_breaths_adler",
            )

        if (lb := len(summed_breaths)) != (lpb := len(pixel_breaths)):
            msg = f"The number of breaths ({lb}) and number of pixel breaths ({lpb}) do not match."
            raise ValueError(msg)

        summed_start_indices = np.searchsorted(eit_data.time, [i.start_time for i in summed_breaths.intervals])

        pixel_start_indices, pixel_middle_indices = _pixel_breath_indices(pixel_breaths.values, eit_data.time)

        t_start_indices = _breathwise_start_indices(
            pixel_start_indices,
            summed_start_indices,
            percentile=self.early_pendelluft_percentile,
        )

        # Save invalid masks before int conversion
        t_start_invalid = np.isnan(t_start_indices[1:-1])  # (num_breaths,)
        pixel_middle_invalid = np.isnan(pixel_middle_indices[1:-1])  # (num_breaths, rows, cols)

        # Remove first and last breaths; NaN entries are guarded by the saved masks above.
        with np.errstate(invalid="ignore"):
            t_start_indices = t_start_indices[1:-1].astype(int)
            pixel_middle_indices = pixel_middle_indices[1:-1].astype(int)

        valid_pixel_mask = ~np.isnan(pixel_impedance).all(axis=0)  # (rows, cols)

        pixel_impedance_derivative = np.diff(pixel_impedance, axis=0)

        tiv_pos_per_pixel_per_breath, tiv_neg_per_pixel_per_breath = _compute_tiv(
            pixel_impedance_derivative,
            t_start_indices,
            pixel_middle_indices,
            t_start_invalid,
            pixel_middle_invalid,
            valid_pixel_mask,
            pixel_impedance.shape[1:],
        )

        # Calculate FRIC_n per breath: TIV_negative_n / (TIV_positive_n + TIV_negative_n)
        fric_per_pixel_per_breath = tiv_neg_per_pixel_per_breath / (
            tiv_pos_per_pixel_per_breath + tiv_neg_per_pixel_per_breath
        )

        tiv_pos_per_breath = np.nansum(tiv_pos_per_pixel_per_breath, axis=(1, 2))
        tiv_neg_per_breath = np.nansum(tiv_neg_per_pixel_per_breath, axis=(1, 2))
        fric_per_breath = tiv_neg_per_breath / (tiv_pos_per_breath + tiv_neg_per_breath)

        tiv_pos_per_pixel = np.nanmean(tiv_pos_per_pixel_per_breath, axis=0)
        tiv_neg_per_pixel = np.nanmean(tiv_neg_per_pixel_per_breath, axis=0)
        fric_per_pixel = tiv_neg_per_pixel / (tiv_pos_per_pixel + tiv_neg_per_pixel)

        # PS: we should think about a good system for storing intermediate
        # results. Maybe something similar to how we use capture for plotting? Make
        # an IO-specific class that handles saving results?

        # Store captures for visualization/debugging
        capture("filtered_global", summed_impedance)
        capture("start_global_inspiration_indices", summed_start_indices)
        capture("eit_data", eit_data)
        capture("pixel_impedance_derivative", pixel_impedance_derivative)
        capture("quarter_index", len(summed_impedance.time) // 4)
        capture("FRIC_i", fric_per_pixel)

        pendelluft_mean = np.nanmean(fric_per_breath)

        _check_output(pendelluft_mean)

        return PendelluftResult(
            mean_value=pendelluft_mean,
            breath_values=IntervalData(
                label="pendelluft_adler_values",
                name="Pendelluft values as determined by PendelluftAdler",
                unit="",
                category="pendelluft",
                intervals=summed_breaths.intervals[1:-1],
                values=fric_per_breath,
            ),
            mean_map=PendelluftMap(fric_per_pixel),
            breath_maps=IntervalData(
                label="pendelluft_adler_maps",
                name="Pendelluft maps as determined by PendelluftAdler",
                unit="",
                category="pendelluft",
                intervals=summed_breaths.intervals[1:-1],
                values=tuple(PendelluftMap(m) for m in fric_per_pixel_per_breath),
            ),
        )


def _pixel_breath_indices(
    values: np.ndarray,
    time: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-pixel breath start and middle (end-of-inspiration) frame indices.

    Args:
        values (np.ndarray): (n_breaths, rows, cols) object array of Breath objects.
        time (np.ndarray): 1D time array for the regional signal.

    Returns:
        tuple: (start_indices, middle_indices), each (n_breaths, rows, cols) float,
            NaN where no valid Breath object was found.
    """
    values = np.asarray(values, dtype=object)
    flat = values.ravel()
    start_times = np.array(
        [b.start_time if isinstance(b, Breath) else np.nan for b in flat],
        dtype=float,
    ).reshape(values.shape)
    middle_times = np.array(
        [b.middle_time if isinstance(b, Breath) else np.nan for b in flat],
        dtype=float,
    ).reshape(values.shape)

    start_indices = np.searchsorted(time, start_times).astype(float)
    middle_indices = np.searchsorted(time, middle_times).astype(float)
    start_indices[np.isnan(start_times)] = np.nan
    middle_indices[np.isnan(middle_times)] = np.nan

    return start_indices, middle_indices


def _compute_tiv(
    derivative: np.ndarray,
    t_start_indices: np.ndarray,
    pixel_middle_indices: np.ndarray,
    t_start_invalid: np.ndarray,
    pixel_middle_invalid: np.ndarray,
    valid_pixel_mask: np.ndarray,
    frame_shape: tuple,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-pixel per-breath positive and negative TIV via cumulative sums.

    Precomputes cumulative sums of the positive and negative derivative components
    once over the full time axis; each breath is then two O(rows x cols) indexed
    lookups rather than a boolean window mask (~50-150 MB per breath).

    Args:
        derivative (np.ndarray): (T-1, rows, cols) frame-to-frame impedance differences.
        t_start_indices (np.ndarray): (num_breaths,) per-breath start frame indices.
        pixel_middle_indices (np.ndarray): (num_breaths, rows, cols) per-pixel end indices.
        t_start_invalid (np.ndarray): (num_breaths,) boolean mask for invalid start indices.
        pixel_middle_invalid (np.ndarray): (num_breaths, rows, cols) mask for invalid end indices.
        valid_pixel_mask (np.ndarray): (rows, cols) True for pixels that are not all-NaN.
        frame_shape (tuple): (rows, cols).

    Returns:
        tuple: (tiv_pos_per_pixel_per_breath, tiv_neg_per_pixel_per_breath),
            each (num_breaths, rows, cols), NaN for invalid entries.
    """
    # Prepend a zero-row so index t maps to "sum of first t elements" (exclusive end).
    zero = np.zeros((1, *frame_shape))
    pos_cumsum = np.concatenate([zero, np.cumsum(np.where(derivative > 0, derivative, 0.0), axis=0)], axis=0)
    neg_cumsum = np.concatenate([zero, np.cumsum(np.where(derivative < 0, -derivative, 0.0), axis=0)], axis=0)

    num_breaths = len(t_start_indices)
    row_idx, col_idx = np.mgrid[0 : frame_shape[0], 0 : frame_shape[1]]  # (rows, cols) for fancy indexing
    n_frames = pos_cumsum.shape[0]

    tiv_pos_per_pixel_per_breath = np.full((num_breaths, *frame_shape), np.nan)
    tiv_neg_per_pixel_per_breath = np.full((num_breaths, *frame_shape), np.nan)

    for b_idx, t_start in enumerate(t_start_indices):
        if t_start_invalid[b_idx]:
            continue

        t_end_2d = pixel_middle_indices[b_idx]  # (rows, cols)
        invalid = pixel_middle_invalid[b_idx] | (t_end_2d <= t_start)  # (rows, cols)
        t_end_clamped = np.clip(np.where(invalid, t_start, t_end_2d), 0, n_frames - 1)

        pos_sum = pos_cumsum[t_end_clamped, row_idx, col_idx] - pos_cumsum[t_start, row_idx, col_idx]
        neg_sum = neg_cumsum[t_end_clamped, row_idx, col_idx] - neg_cumsum[t_start, row_idx, col_idx]

        has_window = valid_pixel_mask & ~invalid & (t_end_2d > t_start)
        tiv_pos_per_pixel_per_breath[b_idx] = np.where(has_window, pos_sum, np.nan)
        tiv_neg_per_pixel_per_breath[b_idx] = np.where(has_window, neg_sum, np.nan)

    return tiv_pos_per_pixel_per_breath, tiv_neg_per_pixel_per_breath


def _breathwise_start_indices(
    pixel_start_indices: np.ndarray,
    start_global_inspiration_indices: np.ndarray,
    percentile: float = 5.0,
) -> np.ndarray:
    """Compute per-breath start index from the earliest-starting fraction of pixels.

    Takes the given percentile of per-pixel start indices across the frame, then
    clips to the global inspiration start so t_start never exceeds the global onset.

    Args:
        pixel_start_indices (np.ndarray): (n_breaths, rows, cols) pixel start indices.
        start_global_inspiration_indices (np.ndarray): (n_breaths,) global start indices.
        percentile (float): Percentile of pixel start indices to use (0-100). Default = 5.0.

    Returns:
        np.ndarray: (n_breaths,) per-breath start indices (float, NaN if no active pixels).
    """
    start_indices = np.nanpercentile(
        pixel_start_indices,
        percentile,
        axis=(1, 2),
        method="higher",
    )
    return np.clip(start_indices, None, start_global_inspiration_indices)


def _check_output(pendelluft_mean: float) -> None:
    if (pendelluft_mean < MIN_MEAN_PENDELLUFT_VALUE) or (pendelluft_mean > MAX_MEAN_PENDELLUFT_VALUE):
        msg = f"The mean pendelluft value ({pendelluft_mean}) is outside of the range of possible values."
        error = ValueError(msg)
        if sys.version_info >= (3, 11):
            error.add_note("This can indicate a problem with the input data or the algorithm itself.")
        raise error
