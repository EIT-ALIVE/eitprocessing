import sys
from dataclasses import dataclass
from typing import Literal

import numpy as np

from eitprocessing.datahandling.breath import Breath
from eitprocessing.datahandling.continuousdata import ContinuousData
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
DEFAULT_LATE_PENDELLUFT_PERCENTILE = 95.0
MIN_MEAN_DFRIC_VALUE = 0.0
MAX_MEAN_DFRIC_VALUE = 1.0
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

        summed_breaths, pixel_breaths = _get_breaths(
            eit_data, summed_impedance, breaths, pixel_breaths, pixel_breaths_label="pixel_breaths_adler"
        )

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


@dataclass(frozen=True)
class PendelluftDFRIC:
    """Pendelluft quantification as the destination FRIC (dFRIC), an adaptation of the method by Adler et al.

    Adler et al. (https://doi.org/10.1088/1361-6579/ad7fca) describe a pendelluft quantification method (FRIC) that
    focuses on the regions air moves away from. This is implemented in `PendelluftAdler`, and is also called the source
    FRIC (sFRIC). The destination FRIC (dFRIC) instead focuses on the regions air moves towards: pixels that inflate
    before (nearly) all other pixels have started inflating (https://doi.org/10.1186/s13054-026-06510-y).

    An important difference between the method by Adler et al. and the dFRIC is how the ratio between early impedance
    change and the total impedance change is calculated. Adler et al. divides by the sum of the amount of deflation and
    inflation, while the dFRIC only divides by the amount of inflation. Therefore, they represent slightly different
    concepts. The value by Adler et al. is a fraction of the total impedance change (in either direction) since
    `t_start`, while the dFRIC is a fraction of the impedance *increase* since `t_start`.

    In short, the algorithm takes these steps:

      - find the start and end of inspiration in each pixel;
      - per breath, find the time at which a percentage of pixels (set by `late_pendelluft_percentile`, default: 95%)
        have started inflation (`t_start`); `t_start` is never earlier than the start of the global breath;
      - per pixel, calculate the increase of impedance (by integrating the positive part of the impedance change) from
        the start of inspiration in that pixel until `t_start` (early inflation);
      - per pixel, calculate the increase of impedance from `t_start` until the end of inspiration in that pixel (late
        inflation);
      - calculate pixel-wise pendelluft as the ratio between the early inflation and the total inflation;
      - calculate the total pendelluft value as the ratio between the summed early inflation and the summed total
        inflation.

    Pixels that start inflating after `t_start` have no early inflation. Pixels that reach their end of inspiration
    before or at `t_start` are left out of that breath.

    Pixel breaths can't be determined for the first and last breath, so these are left out of the results.

    The mean pendelluft map is not the mean of the pendelluft maps per breath. Instead, the early and late inflation are
    averaged over all breaths, after which the ratio is calculated. Because pendelluft is a ratio, the pixel values do
    not add up to the total pendelluft value.

    Args:
      late_pendelluft_percentile (float): the percentage of pixels that have started inflation at `t_start`
    """

    late_pendelluft_percentile: float = DEFAULT_LATE_PENDELLUFT_PERCENTILE

    def apply(
        self,
        eit_data: EITData,
        breaths: IntervalData | None = None,
        pixel_breaths: IntervalData | None = None,
        captures: dict | None = None,
    ) -> PendelluftResult:
        """Calculate pendelluft as the destination FRIC (dFRIC).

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
          ValueError: if the resulting mean pendelluft value is outside the range 0 to 1, which is outside of the
            range of possible values; this indicates a problem with the input data or the algorithm itself.
        """
        capture = make_capture(captures)

        pixel_impedance = eit_data.pixel_impedance
        summed_impedance = eit_data.get_summed_impedance()

        summed_breaths, pixel_breaths = _get_breaths(
            eit_data, summed_impedance, breaths, pixel_breaths, pixel_breaths_label="pixel_breaths_dfric"
        )

        summed_start_indices = np.searchsorted(eit_data.time, [i.start_time for i in summed_breaths.intervals])

        pixel_start_indices, pixel_middle_indices = _pixel_breath_indices(pixel_breaths.values, eit_data.time)

        # t_start is the time at which most pixels have started inflating, but not earlier than the global start
        t_start_indices = _breathwise_start_indices(
            pixel_start_indices,
            summed_start_indices,
            percentile=self.late_pendelluft_percentile,
            method="higher",
            clip="earlier",
        )

        valid_pixel_mask = ~np.isnan(pixel_impedance).all(axis=0)  # (rows, cols)

        pixel_impedance_derivative = np.diff(pixel_impedance, axis=0)

        # Remove first and last breaths
        early_inflation_per_pixel_per_breath, late_inflation_per_pixel_per_breath = _compute_early_late_inflation(
            pixel_impedance_derivative,
            t_start_indices[1:-1],
            pixel_start_indices[1:-1],
            pixel_middle_indices[1:-1],
            valid_pixel_mask,
        )

        total_inflation_per_pixel_per_breath = (
            early_inflation_per_pixel_per_breath + late_inflation_per_pixel_per_breath
        )
        dfric_per_pixel_per_breath = early_inflation_per_pixel_per_breath / total_inflation_per_pixel_per_breath

        early_inflation_per_breath = np.nansum(early_inflation_per_pixel_per_breath, axis=(1, 2))
        total_inflation_per_breath = np.nansum(total_inflation_per_pixel_per_breath, axis=(1, 2))
        dfric_per_breath = early_inflation_per_breath / total_inflation_per_breath

        early_inflation_per_pixel = np.nanmean(early_inflation_per_pixel_per_breath, axis=0)
        late_inflation_per_pixel = np.nanmean(late_inflation_per_pixel_per_breath, axis=0)
        dfric_per_pixel = early_inflation_per_pixel / (early_inflation_per_pixel + late_inflation_per_pixel)

        # PS: we should think about a good system for storing intermediate
        # results. Maybe something similar to how we use capture for plotting? Make
        # an IO-specific class that handles saving results?

        # Store captures for visualization/debugging
        capture("filtered_global", summed_impedance)
        capture("start_global_inspiration_indices", summed_start_indices)
        capture("eit_data", eit_data)
        capture("pixel_impedance_derivative", pixel_impedance_derivative)
        capture("quarter_index", len(summed_impedance.time) // 4)
        capture("dFRIC_i", dfric_per_pixel)

        pendelluft_mean = np.nanmean(dfric_per_breath)

        _check_dfric_output(pendelluft_mean)

        return PendelluftResult(
            mean_value=pendelluft_mean,
            breath_values=IntervalData(
                label="pendelluft_dfric_values",
                name="Pendelluft values as determined by PendelluftDFRIC",
                unit="",
                category="pendelluft",
                intervals=summed_breaths.intervals[1:-1],
                values=dfric_per_breath,
            ),
            mean_map=PendelluftMap(dfric_per_pixel),
            breath_maps=IntervalData(
                label="pendelluft_dfric_maps",
                name="Pendelluft maps as determined by PendelluftDFRIC",
                unit="",
                category="pendelluft",
                intervals=summed_breaths.intervals[1:-1],
                values=tuple(PendelluftMap(m) for m in dfric_per_pixel_per_breath),
            ),
        )


def _get_breaths(
    eit_data: EITData,
    summed_impedance: ContinuousData,
    breaths: IntervalData | None,
    pixel_breaths: IntervalData | None,
    pixel_breaths_label: str,
) -> tuple[IntervalData, IntervalData]:
    """Get the global breaths and pixel breaths, determining those that are not provided.

    Args:
        eit_data (EITData): data to find the pixel breaths in.
        summed_impedance (ContinuousData): summed impedance to find the global breaths in.
        breaths (IntervalData | None): pre-determined global breaths; if None, the pixel breaths are used if provided,
            otherwise they are determined using `BreathDetection()`.
        pixel_breaths (IntervalData | None): pre-determined pixel breaths; if None, they are determined using
            `PixelBreath()`.
        pixel_breaths_label (str): label of the pixel breaths, if they are determined.

    Returns:
        tuple: (breaths, pixel_breaths).

    Raises:
        ValueError: if there are fewer than 3 breaths.
        ValueError: if the number of breaths and pixel breaths do not match.
    """
    if breaths is None and pixel_breaths is None:
        bd = breath_detection.BreathDetection()
        breaths = bd.find_breaths(summed_impedance)
    elif breaths is None and pixel_breaths is not None:
        breaths = pixel_breaths

    if len(breaths) < MIN_NUMBER_OF_BREATHS:
        msg = f"Cannot calculate pendelluft with fewer than {MIN_NUMBER_OF_BREATHS} breaths."
        raise ValueError(msg)

    if pixel_breaths is None:
        pb = PixelBreath(phase_correction_mode="phase shift")
        pixel_breaths = pb.find_pixel_breaths(eit_data, summed_impedance, result_label=pixel_breaths_label)

    if (lb := len(breaths)) != (lpb := len(pixel_breaths)):
        msg = f"The number of breaths ({lb}) and number of pixel breaths ({lpb}) do not match."
        raise ValueError(msg)

    return breaths, pixel_breaths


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
    method: Literal["higher", "lower"] = "lower",
    clip: Literal["earlier", "later"] = "later",
) -> np.ndarray:
    """Compute per-breath start index from the earliest-starting fraction of pixels.

    Takes the given percentile of per-pixel start indices across the frame, then
    clips to the global inspiration start so t_start never exceeds the global onset.

    Args:
        pixel_start_indices (np.ndarray): (n_breaths, rows, cols) pixel start indices.
        start_global_inspiration_indices (np.ndarray): (n_breaths,) global start indices.
        percentile (float): Percentile of pixel start indices to use (0-100). Default = 5.0.
        method (str): which side to land on if there is no exact match
        clip (str): clip values that are later or earlier that the summed indices

    Returns:
        np.ndarray: (n_breaths,) per-breath start indices (float, NaN if no active pixels).
    """
    start_indices = np.nanpercentile(
        pixel_start_indices,
        percentile,
        axis=(1, 2),
        method=method,
    )
    if clip == "later":
        return np.clip(start_indices, None, start_global_inspiration_indices)
    return np.clip(start_indices, start_global_inspiration_indices, None)


def _check_output(pendelluft_mean: float) -> None:
    if (pendelluft_mean < MIN_MEAN_PENDELLUFT_VALUE) or (pendelluft_mean > MAX_MEAN_PENDELLUFT_VALUE):
        msg = f"The mean pendelluft value ({pendelluft_mean}) is outside of the range of possible values."
        error = ValueError(msg)
        if sys.version_info >= (3, 11):
            error.add_note("This can indicate a problem with the input data or the algorithm itself.")
        raise error


def _compute_early_late_inflation(
    derivative: np.ndarray,
    t_start_indices: np.ndarray,
    pixel_start_indices: np.ndarray,
    pixel_middle_indices: np.ndarray,
    valid_pixel_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the per-pixel, per-breath impedance increase before and after t_start.

    The early inflation is the summed positive impedance change from the start of the pixel breath until t_start. It is
    0 for pixels that start inflating after t_start. The late inflation is the summed positive impedance change from
    t_start until the end of inspiration of the pixel breath.

    Args:
        derivative (np.ndarray): (T-1, rows, cols) frame-to-frame impedance differences.
        t_start_indices (np.ndarray): (num_breaths,) per-breath t_start frame indices (float, NaN if invalid).
        pixel_start_indices (np.ndarray): (num_breaths, rows, cols) per-pixel start indices (float, NaN if invalid).
        pixel_middle_indices (np.ndarray): (num_breaths, rows, cols) per-pixel end of inspiration indices (float, NaN
            if invalid).
        valid_pixel_mask (np.ndarray): (rows, cols) True for pixels that are not all-NaN.

    Returns:
        tuple: (early_inflation, late_inflation), each (num_breaths, rows, cols), NaN for invalid entries.
    """
    # Prepend a zero-row so index t maps to "sum of first t elements" (exclusive end).
    pos_cumsum = np.concatenate(
        [np.zeros((1, *derivative.shape[1:])), np.cumsum(np.where(derivative > 0, derivative, 0.0), axis=0)], axis=0
    )

    t_start = t_start_indices[:, None, None]
    valid = (
        valid_pixel_mask
        & ~np.isnan(t_start)
        & ~np.isnan(pixel_start_indices)
        & ~np.isnan(pixel_middle_indices)
        & (pixel_middle_indices > t_start)
    )

    # Replace invalid entries by 0 before converting to int; they are set to NaN afterwards.
    t_start_int = np.where(valid, t_start, 0).astype(int)
    pixel_start_int = np.minimum(np.where(valid, pixel_start_indices, 0).astype(int), t_start_int)
    pixel_middle_int = np.where(valid, pixel_middle_indices, 0).astype(int)

    rows, cols = np.indices(derivative.shape[1:])
    early = pos_cumsum[t_start_int, rows, cols] - pos_cumsum[pixel_start_int, rows, cols]
    late = pos_cumsum[pixel_middle_int, rows, cols] - pos_cumsum[t_start_int, rows, cols]

    return np.where(valid, early, np.nan), np.where(valid, late, np.nan)


def _check_dfric_output(pendelluft_mean: float) -> None:
    if (pendelluft_mean < MIN_MEAN_DFRIC_VALUE) or (pendelluft_mean > MAX_MEAN_DFRIC_VALUE):
        msg = f"The mean pendelluft value ({pendelluft_mean}) is outside of the range of possible values."
        error = ValueError(msg)
        if sys.version_info >= (3, 11):
            error.add_note("This can indicate a problem with the input data or the algorithm itself.")
        raise error
