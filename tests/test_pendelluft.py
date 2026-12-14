import itertools
from collections.abc import Callable
from types import ModuleType
from typing import Final

import numpy as np
import pytest
from numpy import typing as npt

from eitprocessing.datahandling.eitdata import EITData
from eitprocessing.parameters.pendelluft import adler, menga
from eitprocessing.parameters.pendelluft._shared import PendelluftResult
from eitprocessing.parameters.pendelluft.adler import PendelluftAdler
from eitprocessing.parameters.pendelluft.coppadoro import PendelluftCoppadoro
from eitprocessing.parameters.pendelluft.menga import PendelluftMenga
from eitprocessing.parameters.pendelluft.sang import PendelluftSang

MINUTE: Final = 60


@pytest.fixture
def signal_factory() -> Callable[[float, float, npt.ArrayLike, float], EITData]:
    def time_shifted_signal(
        duration: float,
        frequency: float,
        time_shift: npt.NDArray,
        sample_frequency: float = 1.0,
    ) -> EITData:
        time_shift = np.atleast_2d(np.asarray(time_shift, dtype=float))
        if time_shift.min() > 0:
            msg = "Time shift can't be all positive."
            raise ValueError(msg)
        if time_shift.max() < 0:
            msg = "Time shift can't be all negative."
            raise ValueError(msg)

        sample_shift = np.asarray(time_shift * sample_frequency, dtype=int)
        n_prepadding = int(np.abs(time_shift.min()) * sample_frequency)
        n_postpadding = int(time_shift.max() * sample_frequency)
        n_signal = int(duration * sample_frequency)
        full_time = (np.arange(n_signal + n_prepadding + n_postpadding) - n_prepadding) / sample_frequency

        signal = np.zeros((n_signal, *sample_shift.shape), dtype=float)
        cos = np.cos(full_time * np.pi * 2 * frequency)

        for r, c in np.ndindex(sample_shift.shape):
            first = n_prepadding + sample_shift[r, c]
            last = first + n_signal
            signal[:, r, c] = cos[first:last]

        return EITData(
            path="",
            nframes=n_signal,
            time=full_time[n_prepadding : len(full_time) - n_postpadding],
            sample_frequency=sample_frequency,
            vendor="simulated",
            pixel_impedance=signal,
        )

    return time_shifted_signal


@pytest.fixture
def simple_signal(signal_factory: Callable[[...], EITData]) -> EITData:
    time_shift = np.asarray([[-1.5, -1.0, -0.5], [-1.0, -0.5, 0], [-0.5, 0, 0.5], [0, 0.5, 1]])
    return signal_factory(60, 10 / MINUTE, time_shift, sample_frequency=20)


def test_adler(simple_signal: EITData):
    pd_adler = PendelluftAdler().apply(simple_signal)
    assert np.all(np.diff(pd_adler.mean_map.values, axis=0) <= 0)
    assert np.all(np.diff(pd_adler.mean_map.values, axis=1) <= 0)
    _test_result_consistency(pd_adler, simple_signal.pixel_impedance.shape[1:])


def test_menga(simple_signal: EITData):
    pd_menga = PendelluftMenga().apply(simple_signal)
    v_ = pd_menga.mean_map.values
    assert np.all(np.diff(v_[0,]) <= 0)
    assert np.all(np.diff(v_[1,]) <= 0)
    assert np.all(np.diff(v_[3,]) >= 0)
    _test_result_consistency(pd_menga, simple_signal.pixel_impedance.shape[1:])


def test_sang(simple_signal: EITData):
    pd_sang = PendelluftSang().apply(simple_signal)
    v_ = pd_sang.mean_map.values
    assert np.all(np.diff(v_[0,]) <= 0)
    assert np.all(np.diff(v_[1,]) <= 0)
    assert np.all(np.diff(v_[3,]) >= 0)
    _test_result_consistency(pd_sang, simple_signal.pixel_impedance.shape[1:])


def test_coppadoro(simple_signal: EITData):
    pd_coppadoro = PendelluftCoppadoro().apply(simple_signal)
    v_ = pd_coppadoro.mean_map.values
    assert np.all(np.diff(v_, axis=0) < 0)
    assert np.all(np.diff(v_, axis=1) < 0)
    assert v_[0, 0] > 0 > v_[-1, -1]


def _test_result_consistency(result: PendelluftResult, input_shape: tuple[int, int]) -> None:
    assert result.mean_map.shape == input_shape
    assert len(result.breath_maps) == len(result.breath_values)
    assert np.all([np.allclose(a.values, b.values) for a, b in itertools.pairwise(result.breath_maps.values)])


@pytest.mark.parametrize("module", [adler, menga])
@pytest.mark.parametrize("mean_value", [-0.1, 1.1])
def test_mean_value_out_of_range_raises(module: ModuleType, mean_value: float):
    with pytest.raises(ValueError, match="outside of the range of possible values"):
        module._check_output(mean_value)
