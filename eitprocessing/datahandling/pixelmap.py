"""Handling and visualizing pixel-based data maps in EIT analysis.

This module provides classes for working with pixel-based data representations of EIT data. The main class hierarchy
consists of:

- PixelMap: Base class for representing 2D pixel data with visualization and manipulation capabilities.
- TIVMap: Specialized map for Tidal Impedance Variation (TIV) data.
- ODCLMap: Specialized map for Overdistention and Collapse (ODCL) analysis.
- DifferenceMap: Specialized map for visualizing differences between pixel maps.
- PerfusionMap: Specialized map for perfusion analysis.
- PendelluftMap: Specialized map for positive-only pendelluft values (magnitude, no direction).
- SignedPendelluftMap: Specialized map for signed pendelluft values (magnitude and direction/phase).

Plotting configurations for each map are managed via a class inheriting from `PixelMapPlotConfig`, which allows for
flexible configuration of colormap, normalization, colorbar, and other display options. These can be customized per map
type or per instance. `PixelMapPlotConfig` is found in `eitprocessing.plotting.pixelmap`.

All classes are immutable to ensure data integrity during analysis pipelines.

`PixelMap` provides a `replace` method, which allows you to create a copy of the object with one or more attributes
replaced, similar to `dataclasses.replace()` (or `copy.replace() in Python ≥3.13). This is useful for updating data or
configuration in an immutable and chainable way, and supports partial updates of nested configuration (e.g., updating
only a single plotting configuration).

Mathematical Operations:
    `PixelMap` instances support basic mathematical operations (+, -, *, /) with other `PixelMap` instances or scalar
    values. The operations are applied element-wise to the underlying values. Arrays are not supported: convert them
    with `PixelMap(values)` first, so that shape and type are validated explicitly.

    - Addition (+): Returns a `PixelMap` with values added element-wise.

    - Subtraction (-): Returns a `DifferenceMap` with values subtracted element-wise.

    - Multiplication (*): Returns a `PixelMap` with values multiplied element-wise.

    - Division (/): Returns a `PixelMap` with values divided element-wise. Division by zero results in NaN values with a
      warning.

    When operating with another `PixelMap` of any type, operations typically return the base PixelMap type, except for
    subtraction which returns a DifferenceMap. When operating with scalars, operations return the same type as the
    original `PixelMap`.

    Note: Some `PixelMap` subclasses (like `TIVMap` and `PerfusionMap`) do not allow negative values. Operations that
    might produce negative values with these maps will display appropriate warnings.
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import KW_ONLY, InitVar, asdict, dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar, Literal, NoReturn, TypeVar, cast

import numpy as np
from numpy import typing as npt
from typing_extensions import Self

from eitprocessing.datahandling.mixins.arrays import NotAnArray
from eitprocessing.utils import make_capture

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from eitprocessing.plotting.pixelmap import PixelMapPlotConfig, PixelMapPlotting
    from eitprocessing.roi import PixelMask


PixelMapT = TypeVar("PixelMapT", bound="PixelMap")


@dataclass(frozen=True)
class PixelMap(NotAnArray):
    """Map representing a single value for each pixel.

    At initialization, values are conveted to a 2D numpy array of floats. The values are immutable after initialization,
    meaning that the `values` attribute cannot be changed directly. Instead, use the `replace(...)` method to create a
    copy with new values or label.

    For many common cases, specific classes with default plot configurations are available.

    Args:
        values (np.ndarray): 2D array of pixel values.
        label (str | None): Label for the pixel map.
        plot_config (dict | PixelMapPlotConfig | None):
            Plotting configuration controlling colormap, normalization, colorbar, and other display options. Accepts
            both a PixelMapPlotConfig instance or a dict, which is converted to PixelMapPlotConfig during
            initialization. Subclasses provide their own defaults.

    Attributes:
        allow_negative_values (bool): Whether negative values are allowed in the pixel map.
    """

    values: np.ndarray = field(metadata={"array_attribute": True})
    _: KW_ONLY
    label: str | None = None
    plot_config: InitVar[PixelMapPlotConfig]
    _plot_config: PixelMapPlotConfig = field(init=False, repr=False)
    allow_negative_values: ClassVar[bool] = True
    dtype: ClassVar[np.dtype] = np.dtype(float)

    def __init__(
        self,
        values: npt.ArrayLike,
        *,
        label: str | None = None,
        suppress_negative_warning: bool = False,
        suppress_all_nan_warning: bool = False,
        plot_config: PixelMapPlotConfig | dict | None = None,
    ):
        # Checks whether values are convertible to the specified type without losing information.

        try:
            values = np.asarray(values)
            cast_values = np.asarray(values, dtype=self.dtype)
            if not np.array_equal(cast_values, values, equal_nan=True):
                # Raise within try block to catch together with exceptions from previous lines
                msg = "Values are not losslessly convertible to the specified dtype."
                raise ValueError(msg)  # noqa: TRY301

        except ValueError as e:
            msg = f"Values must be convertible to {self.dtype}."
            raise TypeError(msg) from e

        values = cast_values

        if values.ndim != 2:  # noqa: PLR2004, ignore hardcoded value
            msg = f"`values` should have 2 dimensions, not {values.ndim}."
            raise ValueError(msg)

        if not suppress_all_nan_warning and np.all(np.isnan(values)):
            warnings.warn(
                f"{self.__class__.__name__} initialized with all NaN values. "
                "This may lead to unexpected behavior in plotting or analysis.",
                UserWarning,
                stacklevel=2,
            )

        if not self.allow_negative_values and not suppress_negative_warning and np.any(values < 0):
            warnings.warn(
                f"{self.__class__.__name__} initialized with negative values, but `allow_negative_values` is False. "
                "This may lead to unexpected behavior in plotting or analysis.",
                UserWarning,
                stacklevel=2,
            )

        values.flags.writeable = False  # Make the values array immutable
        object.__setattr__(self, "values", values)

        object.__setattr__(self, "label", label)

        if plot_config is None:
            plot_config = {}
        if isinstance(plot_config, dict):
            from eitprocessing.plotting import get_plot_config  # noqa: PLC0415

            default_config = get_plot_config(self)
            plot_config = default_config.update(**plot_config)

        object.__setattr__(self, "_plot_config", plot_config)

    @property
    def shape(self) -> tuple[int, int]:
        """Get the shape of the pixel map values."""
        return self.values.shape

    def normalize(
        self,
        *,
        mode: Literal["zero-based", "symmetric", "maximum", "reference"] = "zero-based",
        reference: float | None = None,
        **kwargs,
    ) -> Self:
        """Normalize the pixel map values.

        Creates a copy of the pixel map with normalized values. Four normalization modes are available.

        - "zero-based" (default): normalizes the values to the range [0, 1] by subtracting the minimum value and
          dividing by the new maximum value. This ensures the lowest resulting value is 0 and the highest resulting
          value is 1.
        - "symmetric": divides the values by the maximum absolute value, resulting in a range of [-1, 1].
        - "maximum": divides the values by the maximum value. If all values are positive, this normalizes them to the
          range [0, 1] without shifting the minimum value to zero. The sign of values does not change. If negative
          values are present, the result may extend below -1.
        - "reference": is similar to "maximum", except it divides by a user-defined reference value. A reference value
          must be provided. Resulting values can fall outside the range [-1, 1].

        NaN values are ignored when normalizing. All-NaN pixel maps results in a ValueError.

        Examples:
        ```
        >>> PixelMap([[1, 3, 5]]).normalize()  # Default is zero-based normalization
        PixelMap(values=array([[0. , 0.5, 1. ]]), ...)

        >>> PixelMap([[1, 3, 5]]).normalize(mode="maximum")
        PixelMap(values=array([[0.2, 0.6, 1. ]]), ...)

        >>> PixelMap([[-8, -1, 2]]).normalize()
        PixelMap(values=array([[0. , 0.7, 1. ]]), ...)

        >>> PixelMap([[-8, -1, 2]]).normalize(mode="symmetric")
        PixelMap(values=array([[-1.   , -0.125,  0.25 ]]), ...)

        >>> PixelMap([[-8, -1, 2]]).normalize(mode="reference", reference=4)
        PixelMap(values=array([[-2.  , -0.25,  0.5 ]]), ...)
        ```

        Args:
            mode (Literal["zero-based", "symmetric", "maximum", "reference"]):
                The normalization mode to use. Defaults to "zero-based".
            reference (float | None):
                The reference value to use for normalization in "reference" mode.
            kwargs (dict):
                Additional keyword arguments to pass to the new PixelMap instance.

        Raises:
            ValueError: If an invalid normalization mode is specified.
            ValueError: If no reference value is provided in "reference" mode.
            ValueError: If a reference value is provided with a mode other than "reference".
            TypeError: If the reference value is not a number.
            ZeroDivisionError:
                If normalization by zero is attempted (either `reference=0`, or the maximum (absolute) value in the
                values is 0).
            ValueError: If normalization by NaN is attempted (either `reference=np.nan`, or all values are NaN).

        Warns:
            UserWarning:
                If normalization by a negative number is attempted (either `reference` is negative, or all values are
                negative). This results in inverting the sign of the values.
        """
        if reference is not None and mode != "reference":
            msg = "`reference` can only be used with `mode='reference'`."
            raise ValueError(msg)

        if mode == "reference":
            if reference is None:
                msg = "`reference` must be provided when `mode='reference'`."
                raise ValueError(msg)
            if not isinstance(reference, (float, int)):
                msg = "`reference` must be a number."
                raise TypeError(msg)
            self._check_normalization_reference(reference)

        if np.all(np.isnan(self.values)):
            msg = "Cannot normalize a PixelMap with all NaN values."
            raise ValueError(msg)

        reference_: float
        match mode:
            case "symmetric":
                values = self.values
                reference_ = np.nanmax(np.abs(self.values))
            case "zero-based":
                values = self.values - np.nanmin(self.values)
                reference_ = np.nanmax(values)
            case "maximum":
                values = self.values
                reference_ = np.nanmax(values)
            case "reference":
                values = self.values
                reference_ = cast("float", reference)
            case _:
                msg = f"Unknown normalization mode: {mode}"
                raise ValueError(msg)

        self._check_normalization_reference(reference_)

        new_values = values / reference_

        return self.update(values=new_values, **kwargs)

    @staticmethod
    def _check_normalization_reference(reference_: float) -> None:
        if reference_ == 0:
            msg = "Normalization by zero is not allowed."
            exc = ZeroDivisionError(msg)
            if sys.version_info >= (3, 11):
                exc.add_note(
                    "You are either trying to normalize by 0 explicitly, "
                    "or are providing a PixelMap with no non-zero values."
                )
            raise exc
        if np.isnan(reference_):
            msg = "Normalization by NaN is not allowed."
            exc = ValueError(msg)
            if sys.version_info >= (3, 11):
                exc.add_note(
                    "You are either trying to normalize by NaN explicitly, "
                    "or are providing a PixelMap with no non-NaN values."
                )
            raise exc
        if reference_ < 0:
            warnings.warn(
                "Normalization by a negative number may lead to unexpected results.", UserWarning, stacklevel=2
            )

    def create_mask_from_threshold(
        self,
        threshold: float,
        *,
        comparator: Callable = np.greater_equal,
        use_magnitude: bool = False,
        fraction_of_max: bool = False,
        captures: dict | None = None,
    ) -> PixelMask:
        """Create a pixel mask from the pixel map based on threshold values.

        The values of the pixel map are compared to the threshold values. By default, the comparator is `>=`
        (`np.greater_equal`), such that the resulting mask is 1.0 where the map values are at least the threshold
        values, and NaN elsewhere. The comparator can be set to any comparison function, e.g.`np.less`, a function from
        the `operator` module or custom function which takes pixel map values array and threshold as arguments, and
        returns a boolean array with the same shape as the array.

        If `use_magnitude` is True, absolute values are compared to the threshold.

        If `fraction_of_max` is True, the threshold is interpreted as a fraction of the maximum value in the map. For
        example, a threshold of 0.2 with `fraction_of_max=True` will create a mask where values are at least 20% of the
        maximum value.

        The shape of the pixel mask is the same as the shape of the pixel map.

        Args:
            threshold (float): The threshold value or fraction, depending on `fraction_of_max` argument.
            comparator (Callable): A function that compares pixel values against the threshold.
            use_magnitude (bool): If True, apply the threshold to the absolute values of the pixel map.
            fraction_of_max (bool): If True, interpret threshold as a fraction of the maximum value.
            captures (dict | None):
                An optional dictionary to capture intermediate results. If None, no captures are made.

        Returns:
            PixelMask:
                A PixelMask instance with values 1.0 where comparison is true, and NaN elsewhere.

        Raises:
            TypeError: If `threshold` is not a float or `comparator` is not callable.

        Examples:
        >>> pm = PixelMap([[0.1, 0.5, 0.9]])
        >>> mask = pm.create_mask_from_threshold(0.5)  # Absolute threshold of 0.5
        PixelMask(mask=array([[nan,  1.,  1.]]))

        >>> mask = pm.create_mask_from_threshold(0.5, fraction_of_max=True)  # 50% of max value (=0.45)
        PixelMask(mask=array([[nan,  1.,  1.]]))

        >>> mask = pm.create_mask_from_threshold(0.5, comparator=np.less)
        PixelMask(mask=array([[ 1., nan, nan]]))
        """
        capture = make_capture(captures)

        if not isinstance(threshold, (float, np.floating, int, np.integer)):
            msg = "`threshold` must be a number."
            raise TypeError(msg)

        if not callable(comparator):
            msg = "`comparator` must be a callable function."
            raise TypeError(msg)

        from eitprocessing.roi import PixelMask  # noqa: PLC0415

        compare_values = np.abs(self.values) if use_magnitude else self.values

        if np.all(np.isnan(compare_values)):
            msg = "All values in the pixel map are NaN. Cannot create mask based on threshold."
            raise ValueError(msg)

        if fraction_of_max:
            # Convert the threshold to an absolute value
            max_val = np.nanmax(compare_values)

            actual_threshold = threshold * max_val
        else:
            actual_threshold = threshold
        capture("actual threshold", actual_threshold)

        mask_values = comparator(compare_values, actual_threshold)
        return PixelMask(mask_values)

    @property
    def plotting(self) -> PixelMapPlotting:
        """A utility class for plotting the pixel map with the specified configuration."""
        from eitprocessing.plotting.pixelmap import PixelMapPlotting  # noqa: PLC0415

        return PixelMapPlotting(self)

    def convert_to(self, target_type: type[PixelMapT], *, keep_attrs: bool = False, **kwargs: dict) -> PixelMapT:
        """Convert the pixel map to (a different subclass of) PixelMap.

        This method allows for converting the pixel map to a `PixelMap` or different subclass of `PixelMap`. The `label`
        attribute is copied by default, but a new label can be provided. Other attributes are not copied by default, but
        can be retained by setting `keep_attrs` to True. Additional keyword arguments can be passed to the new instance.

        Args:
            target_type (type[T]): The target subclass to convert to.
            keep_attrs (bool): If True, retains the attributes of the original pixel map in the new instance.
            **kwargs (dict): Additional keyword arguments to pass to the new instance.

        Returns:
            T: A new instance of the target type with the same values and attributes.
        """
        if not issubclass(target_type, PixelMap):
            msg = "`target_type` must be (a subclass of) PixelMap."
            raise TypeError(msg)

        data = asdict(self)

        if not keep_attrs:
            data.pop("_plot_config")

        data.update(kwargs)

        return target_type(**data)

    def __replace__(self, /, **changes) -> Self:
        """Return a copy of the of the PixelMap instance replacing attributes.

        Similar to dataclass.replace(), but with special handling of `plot_config`. When `plot_config` is
        provided as a dict, it updates the existing `plot_config` instead of replacing them completely.

        Args:
            **changes: New values for attributes to replace.

        Returns:
            Self: A new instance with the replaced attributes.
        """
        if "plot_config" not in changes:
            changes["plot_config"] = self._plot_config
        elif isinstance(changes["plot_config"], dict):
            changes["plot_config"] = self._plot_config.update(**changes["plot_config"])

        return replace(self, **changes)

    update = __replace__

    #: Ufuncs backing an arithmetic operator, mapped to the reflected operator handling `other <operator> pixel_map`.
    _reflected_operators: ClassVar[dict[str, str]] = {
        "add": "__radd__",
        "subtract": "__rsub__",
        "multiply": "__rmul__",
        "divide": "__rtruediv__",
    }

    def __array_ufunc__(self, ufunc: np.ufunc, method: str, *inputs, **kwargs) -> PixelMap:  # noqa: RET503
        """Handle `other <operator> pixel_map`, and refuse all other numpy operations.

        `PixelMap` is not an array (see `NotAnArray`), so numpy operations on it are refused. The exception is an
        arithmetic operator with the pixel map on the right hand side of a non-pixel map, e.g.
        `np.float64(3) * pixel_map`. Numpy routes those here rather than deferring to Python's reflected operator
        protocol, so they are forwarded to the reflected operator, which accepts scalars and rejects arrays with a
        helpful message. Calling a ufunc on two pixel maps, e.g. `np.multiply(map_a, map_b)`, is refused: use the
        operator instead.
        """
        if (
            method == "__call__"
            and not kwargs
            and len(inputs) == 2  # noqa: PLR2004, ignore hardcoded value
            and inputs[1] is self
            and not isinstance(inputs[0], PixelMap)
            and (reflected := self._reflected_operators.get(ufunc.__name__)) is not None
        ):
            return getattr(self, reflected)(inputs[0])

        self._refuse_array_conversion(f" (attempted `numpy.{ufunc.__name__}`)")

    def _validate_other(self, other: float | PixelMap) -> np.ndarray | float:
        """Check that `other` can be combined with this pixel map, and return the values to operate on.

        Pixel maps can only be combined with other pixel maps of the same shape, or with scalars. Arrays are
        deliberately rejected: an array carries no label or plotting configuration, and silently treating it as a
        pixel map hides shape and unit mistakes. Convert it explicitly with `PixelMap(array)` instead.
        """
        if isinstance(other, (int, float, np.number)):
            return other

        if not isinstance(other, PixelMap):
            msg = (
                f"Can't combine `{type(self).__name__}` with `{type(other).__name__}`. Pixel maps can only be "
                "combined with other pixel maps or with scalars. Convert an array with `PixelMap(values)` first."
            )
            raise TypeError(msg)

        if (os := other.values.shape) != (ss := self.values.shape):
            msg = f"Shape of PixelMaps (self: {ss}, other: {os}) do not match."
            raise ValueError(msg)

        return other.values

    def __add__(self, other: float | PixelMap) -> PixelMap:
        new_values = self.values + self._validate_other(other)
        if isinstance(other, PixelMap):
            return PixelMap(new_values)
        return self.update(values=new_values, label=None)

    __radd__ = __add__

    def __sub__(self, other: float | PixelMap) -> PixelMap:
        new_values = self.values - self._validate_other(other)
        if isinstance(other, PixelMap):
            return DifferenceMap(new_values)
        return self.update(values=new_values, label=None)

    def __rsub__(self, other: float | PixelMap) -> PixelMap:
        new_values = -self.values + self._validate_other(other)
        return self.update(values=new_values, label=None)

    def __mul__(self, other: float | PixelMap) -> PixelMap:
        new_values = self.values * self._validate_other(other)
        if isinstance(other, PixelMap):
            return PixelMap(new_values)
        return self.update(values=new_values, label=None)

    __rmul__ = __mul__

    def __truediv__(self, other: float | PixelMap) -> PixelMap:
        other_values = self._validate_other(other)
        if isinstance(other_values, np.ndarray) and 0 in other_values:
            warnings.warn("Dividing by 0 will result in `np.nan` value.", UserWarning, stacklevel=2)

        invalid = np.isnan(self.values) | np.isnan(other_values) | (other_values == 0)
        new_values = np.divide(self.values, other_values, where=~invalid)
        new_values[invalid] = np.nan
        if isinstance(other, PixelMap):
            return PixelMap(new_values)
        return self.update(values=new_values, label=None)

    def __rtruediv__(self, other: float | PixelMap) -> PixelMap:
        other_values = self._validate_other(other)
        if 0 in self.values:
            warnings.warn("Dividing by 0 will result in `np.nan` value.", UserWarning, stacklevel=2)
        invalid = np.isnan(self.values) | np.isnan(other_values) | (self.values == 0)
        new_values = np.divide(other_values, self.values, where=~invalid)
        new_values[invalid] = np.nan

        # other should never be a PixelMap, because this method is only called if other doesn't know how to divide,
        # which it does if it is a PixelMap.

        return self.update(values=new_values, label=None)

    @classmethod
    def from_aggregate(
        cls,
        maps: Sequence[npt.ArrayLike | PixelMap],
        aggregator: Callable[..., np.ndarray],
        **return_attrs,
    ) -> Self:
        """Get a pixel map by aggregating several pixel maps with a specified function.

        The maps can be 2D numpy arrays, sequences that can be converted to 2D numpy arrays (e.g., nested lists), or
        PixelMap objects. The aggregation is performed using the provided function along the first axis of the stacked
        maps. NaN values are typically ignored by using numpy's nan-aware functions (np.nanmean, np.nanmedian, etc.).

        Returns the same class as this function was called from. Keyword arguments are passed to the initializer
        of that object.

        Args:
            maps: list/tuple of maps to be aggregated
            aggregator: Function to aggregate the maps along the first axis. Should accept an array and axis parameter.
            **return_attrs: Keyword arguments to be passed to the initializer of the return object

        Returns:
            Self: A new instance with the aggregated values of the pixel maps.

        Examples:
            >>> maps = [PixelMap([[1, 2]]), PixelMap([[3, 4]]), PixelMap([[5, 6]])]
            >>> TIVMap.from_aggregate(maps, np.nanmean)  # Mean: [[3, 4]]
            >>> TIVMap.from_aggregate(maps, np.nanmedian)  # Median: [[3, 4]]
            >>> TIVMap.from_aggregate(maps, np.nanmax)  # Maximum: [[5, 6]]
            >>> TIVMap.from_aggregate(maps, np.nanmin)  # Minimum: [[1, 2]]
            >>> TIVMap.from_aggregate(maps, lambda x, axis: np.nanpercentile(x, 75, axis=axis))  # 75th percentile
        """

        def _get_values(map_: npt.ArrayLike | PixelMap) -> np.ndarray:
            if isinstance(map_, PixelMap):
                return map_.values

            map_ = np.asarray(map_, dtype=float)

            if map_.ndim != 2:  # noqa: PLR2004, ignore hardcoded value
                msg = f"Map {map_} should have 2 dimensions, not {map_.ndim}."
                raise ValueError(msg)

            return map_

        stacked = np.stack([_get_values(map_) for map_ in maps])

        included_pixels = ~np.all(np.isnan(stacked), axis=0)
        aggregated_values = np.full(stacked.shape[1:], np.nan)
        aggregated_values[included_pixels] = aggregator(stacked[:, included_pixels], axis=0)

        return cls(values=aggregated_values, **return_attrs)

    def to_boolean_array(self, *, zero: bool = False) -> np.ndarray:
        """Convert the pixel map values to a boolean array.

        NaN values are replaced with False, and the resulting array is cast to boolean. 0-values are converted to False
        by default. Provided `zero=True` in case you want to treat 0-values as True.

        Returns:
            np.ndarray: A 2D numpy array of booleans, where NaN values are replaced with False.
        """
        values = self.values.copy()
        if zero is True:
            values[values == 0] = 1
        np.nan_to_num(values, nan=0, copy=False)
        return values.astype(bool)

    def to_integer_array(self) -> np.ndarray:
        """Convert the pixel map values to an integer array.

        NaN values are replaced with 0, and the resulting array is cast to integers.

        Returns:
            np.ndarray: A 2D numpy array of integers, where NaN values are replaced with 0.
        """
        return self.to_non_nan_array(nan=0, dtype=int)

    def to_non_nan_array(self, *, nan: float = 0.0, dtype: type | np.dtype = float) -> np.ndarray:
        """Convert the pixel map values to a numpy array, replacing NaN with a fill value.

        Args:
            nan (float): The value to replace NaN values with. Defaults to 0.0.
            dtype (type | np.dtype): The data type of the resulting array. Defaults to float.

        Returns:
            np.ndarray: A 2D numpy array with NaN values replaced by `nan` and cast to the specified `dtype`.
        """
        return np.nan_to_num(self.values, nan=nan).astype(dtype)


@dataclass(frozen=True, init=False)
class TIVMap(PixelMap):
    """Pixel map representing the tidal impedance variation."""


@dataclass(frozen=True, init=False)
class AmplitudeMap(PixelMap):
    """Pixel map representing the amplitude."""

    allow_negative_values: ClassVar[bool] = False


@dataclass(frozen=True, init=False)
class ODCLMap(PixelMap):
    """Pixel map representing normalized overdistention and collapse.

    Values between -1 and 0 (-100% to 0%) represent compliance change due to collapse , while values between 0 and 1 (0%
    to 100%) represent compliance change due to overdistention.
    """


@dataclass(frozen=True, init=False)
class DifferenceMap(PixelMap):
    """Pixel map representing the difference between two pixel maps.

    Values are centered around zero, with positive values indicating an increase and negative values indicating a
    decrease in the pixel values compared to a reference map. If the values are all expected to be positive, consider
    converting to a normal `PixelMap` or other subclass instead.
    """


@dataclass(frozen=True, init=False)
class PerfusionMap(PixelMap):
    """Pixel map representing perfusion values.

    Values represent perfusion, where higher values indicate more perfusion. The values are expected to be non-negative,
    with 0 representing no perfusion.
    """

    allow_negative_values: ClassVar[bool] = False


@dataclass(frozen=True, init=False)
class PendelluftMap(PixelMap):
    """Pixel map representing positive-only pendelluft values.

    Values represent pendelluft magnitude as positive values. There is no distinction between pixels with early inflation
    and pixels with late inflation. Alternatively, you can use a SignedPendelluftMap for signed data.
    """

    allow_negative_values: ClassVar[bool] = False


@dataclass(frozen=True, init=False)
class SignedPendelluftMap(PixelMap):
    """Pixel map representing pendelluft values as signed values.

    Values represent pendelluft magnitude. Negative values indicate pixels that have early inflation (before the global
    inflation starts), while positive values indicate pixels that have late inflation (after the global inflation
    starts).
    """


@dataclass(frozen=True, init=False)
class IntegerMap(PixelMap):
    """Pixel map with integer values.

    This class is a wrapper around PixelMap that ensures the values are integers. It is useful for pixel maps that
    represent labels or discrete values.
    """

    dtype: ClassVar[np.dtype] = np.dtype(int)

    def normalize(self, *args, **kwargs) -> NoReturn:
        """Normalization is not supported for IntegerMap."""
        msg = "Normalization is not supported for IntegerMap."
        raise NotImplementedError(msg)
