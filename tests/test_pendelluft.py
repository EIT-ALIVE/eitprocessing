import itertools
from collections.abc import Callable
from typing import Final

import numpy as np
import pytest
from numpy import typing as npt

from eitprocessing.datahandling.eitdata import EITData
from eitprocessing.features.breath_detection import BreathDetection
from eitprocessing.features.pixel_breath import PixelBreath
from eitprocessing.parameters.pendelluft import _adler, _cornejo, _sang_menga
from eitprocessing.parameters.pendelluft._adler import PendelluftAdler, PendelluftDFRIC
from eitprocessing.parameters.pendelluft._coppadoro import PendelluftCoppadoro
from eitprocessing.parameters.pendelluft._cornejo import PendelluftCornejo
from eitprocessing.parameters.pendelluft._sang_menga import PendelluftMenga, PendelluftSang
from eitprocessing.parameters.pendelluft._shared import PendelluftResult, _check_output
from eitprocessing.roi import get_geometric_mask

MINUTE: Final = 60
ALL_METHODS: Final = [
    PendelluftAdler,
    PendelluftCoppadoro,
    PendelluftCornejo,
    PendelluftDFRIC,
    PendelluftMenga,
    PendelluftSang,
]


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
def simple_signal(signal_factory: Callable[..., EITData]) -> EITData:
    time_shift = np.asarray([[-1.5, -1.0, -0.5], [-1.0, -0.5, 0], [-0.5, 0, 0.5], [0, 0.5, 1]])
    return signal_factory(60, 10 / MINUTE, time_shift, sample_frequency=20)


def test_adler(simple_signal: EITData):
    pd_adler = PendelluftAdler().apply(simple_signal)
    assert np.all(np.diff(pd_adler.mean_map.values, axis=0) <= 0)
    assert np.all(np.diff(pd_adler.mean_map.values, axis=1) <= 0)
    _test_result_consistency(pd_adler, simple_signal.pixel_impedance.shape[1:])


def test_dfric(simple_signal: EITData):
    # Pixels with a larger time shift start inflating earlier, and have more early inflation
    pd_dfric = PendelluftDFRIC().apply(simple_signal)
    assert np.all(np.diff(pd_dfric.mean_map.values, axis=0) >= 0)
    assert np.all(np.diff(pd_dfric.mean_map.values, axis=1) >= 0)
    assert pd_dfric.mean_map.values[-1, -1] > pd_dfric.mean_map.values[0, 0]
    _test_result_consistency(pd_dfric, simple_signal.pixel_impedance.shape[1:])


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


@pytest.mark.parametrize(
    ("min_value", "max_value", "inside", "outside"),
    [
        pytest.param(
            _adler.MIN_MEAN_PENDELLUFT_VALUE, _adler.MAX_MEAN_ADLER_VALUE, (0.0, 0.5), (-0.1, 0.6), id="adler"
        ),
        pytest.param(
            _adler.MIN_MEAN_PENDELLUFT_VALUE, _adler.MAX_MEAN_DFRIC_VALUE, (0.0, 1.0), (-0.1, 1.1), id="dfric"
        ),
        pytest.param(
            _cornejo.MIN_MEAN_PENDELLUFT_VALUE,
            _cornejo.MAX_MEAN_PENDELLUFT_VALUE,
            (-1.0, 0.0),
            (-1.1, 0.1),
            id="cornejo",
        ),
        pytest.param(
            _sang_menga.MIN_MEAN_PENDELLUFT_VALUE, _sang_menga.MAX_MEAN_MENGA_VALUE, (0.0, 1.0), (-0.1, 1.1), id="menga"
        ),
        pytest.param(_sang_menga.MIN_MEAN_PENDELLUFT_VALUE, None, (0.0, 1.1), (-0.1,), id="sang"),
    ],
)
def test_mean_value_range(
    min_value: float, max_value: float | None, inside: tuple[float, ...], outside: tuple[float, ...]
):
    for mean_value in inside:
        _check_output(mean_value, min_value, max_value)
    for mean_value in outside:
        with pytest.raises(ValueError, match="outside of the range of possible values"):
            _check_output(mean_value, min_value, max_value)


def test_total_values(signal_factory: Callable[..., EITData]):
    # The shifts are symmetrical, so the global signal has no time shift
    frequency = 10 / MINUTE
    time_shift = np.array([[-0.75], [-0.25], [0.25], [0.75]])
    signal = signal_factory(60, frequency, time_shift, sample_frequency=20)

    # Every pixel has amplitude 2 and TIV 2 * cos(phi)
    cos_phi = np.cos(2 * np.pi * frequency * time_shift)
    sum_amplitude, sum_tiv = 2 * cos_phi.size, 2 * cos_phi.sum()

    # (sum of amplitudes - sum of TIVs) / sum of amplitudes or sum of TIVs
    assert PendelluftMenga().apply(signal).mean_value == pytest.approx(1 - sum_tiv / sum_amplitude, abs=1e-3)
    assert PendelluftSang().apply(signal).mean_value == pytest.approx(sum_amplitude / sum_tiv - 1, abs=1e-3)

    # sum of (value at T_0 - minimum) / TIV
    assert PendelluftCoppadoro().apply(signal).mean_value == pytest.approx((1 - cos_phi).sum() / sum_tiv, abs=1e-3)


@pytest.mark.parametrize("percentile", [0, 100])
def test_adler_total_value(signal_factory: Callable[..., EITData], percentile: float):
    frequency = 10 / MINUTE
    time_shift = np.array([[-0.75], [-0.25], [0.25], [0.75]])
    signal = signal_factory(60, frequency, time_shift, sample_frequency=20)

    # At percentile 0, t_start is the start of the earliest pixel. At percentile 100, it is clipped to the global start.
    pixel_start = -time_shift
    t_start = {0: pixel_start.min(), 100: 0.0}[percentile]

    phase = 2 * np.pi * frequency * (t_start - pixel_start)
    decrease = np.where(phase < 0, 1 - np.cos(phase), 0)
    increase = np.where(phase < 0, 2, 1 + np.cos(phase))

    result = PendelluftAdler(early_pendelluft_percentile=percentile).apply(signal)
    assert result.mean_value == pytest.approx(decrease.sum() / (decrease + increase).sum(), abs=1e-3)


@pytest.mark.parametrize("percentile", [0, 50, 100])
def test_dfric_values(signal_factory: Callable[..., EITData], percentile: float):
    frequency = 10 / MINUTE
    time_shift = np.array([[-0.75], [-0.25], [0.25], [0.75]])
    signal = signal_factory(60, frequency, time_shift, sample_frequency=20)

    # t_start is the latest pixel start at percentile 100 and the third pixel start at percentile 50 (method "higher").
    # At percentile 0, the earliest pixel start (-0.75) is clipped to the global start.
    pixel_start = -time_shift
    t_start = {0: 0.0, 50: 0.25, 100: 0.75}[percentile]

    # Every pixel increases by 2 during inspiration; early inflation is the increase from the pixel start until t_start
    phase = 2 * np.pi * frequency * (t_start - pixel_start)
    early = np.where(phase > 0, 1 - np.cos(phase), 0)

    result = PendelluftDFRIC(late_pendelluft_percentile=percentile).apply(signal)
    assert result.mean_value == pytest.approx(early.sum() / (2 * early.size), abs=1e-3)
    np.testing.assert_allclose(result.mean_map.values, early / 2, atol=1e-3)
    for breath_map in result.breath_maps.values:
        np.testing.assert_allclose(breath_map.values, early / 2, atol=1e-3)


def test_dfric_is_time_reversed_adler(signal_factory: Callable[..., EITData]):
    # Flipping a cosine in time is the same as negating its time shift. The shifts are not symmetrical around 0, so the
    # flipped signal differs from the original.
    frequency = 10 / MINUTE
    time_shift = np.arange(-1.0, 0.55, 0.05)[:, None]
    signal = signal_factory(60, frequency, time_shift, sample_frequency=20)
    flipped = signal_factory(60, frequency, -time_shift, sample_frequency=20)

    adler_result = PendelluftAdler().apply(signal)
    dfric_result = PendelluftDFRIC().apply(flipped)
    assert adler_result.mean_value != pytest.approx(PendelluftAdler().apply(flipped).mean_value)

    # In time, Adler's deflation before the start of a pixel (D) mirrors dFRIC's early inflation. Adler divides D by D
    # plus the inflation (A), while dFRIC divides D by A only: dFRIC = D / A = sFRIC / (1 - sFRIC).
    def sfric_to_dfric(sfric: npt.ArrayLike) -> npt.ArrayLike:
        return sfric / (1 - sfric)

    assert dfric_result.mean_value == pytest.approx(sfric_to_dfric(adler_result.mean_value), abs=1e-3)
    np.testing.assert_allclose(dfric_result.mean_map.values, sfric_to_dfric(adler_result.mean_map.values), atol=1e-3)


def test_coppadoro_signed_values(signal_factory: Callable[..., EITData]):
    frequency = 10 / MINUTE
    time_shift = np.array([[-0.75], [-0.25], [0.25], [0.75]])
    signal = signal_factory(60, frequency, time_shift, sample_frequency=20)

    cos_phi = np.cos(2 * np.pi * frequency * time_shift)
    direction = -np.sign(time_shift)  # negative shifts are late (positive), positive shifts are early (negative)

    result = PendelluftCoppadoro().apply(signal)
    np.testing.assert_allclose(result.mean_map.values, direction * (1 - cos_phi) / (2 * cos_phi.sum()), atol=1e-3)


@pytest.mark.parametrize("method", [PendelluftCoppadoro, PendelluftMenga, PendelluftSang])
def test_mean_map_is_mean_of_breath_maps(signal_factory: Callable[..., EITData], method: type):
    # At this low sample frequency, the peaks are sampled at a different phase in each breath, so the TIVs differ
    signal = signal_factory(60, 11 / MINUTE, [[-1.0], [-0.5], [0.5], [1.0]], sample_frequency=2)
    result = method().apply(signal)

    assert not np.allclose(result.breath_maps.values[0].values, result.breath_maps.values[1].values)

    expected = np.mean([map_.values for map_ in result.breath_maps.values], axis=0)
    np.testing.assert_allclose(result.mean_map.values, expected)


@pytest.mark.parametrize("method", [PendelluftAdler, PendelluftDFRIC])
def test_mean_map_is_not_mean_of_breath_maps(signal_factory: Callable[..., EITData], method: type):
    # The mean map is the ratio of the averaged components, not the average of the ratios per breath
    signal = signal_factory(60, 11 / MINUTE, [[-1.0], [-0.5], [0.5], [1.0]], sample_frequency=2)
    result = method().apply(signal)

    mean_of_breath_maps = np.mean([map_.values for map_ in result.breath_maps.values], axis=0)
    assert not np.allclose(result.mean_map.values, mean_of_breath_maps)


@pytest.mark.parametrize(
    ("method", "n_excluded"),
    [(PendelluftAdler, 2), (PendelluftCoppadoro, 1), (PendelluftDFRIC, 2), (PendelluftMenga, 2), (PendelluftSang, 2)],
)
def test_excluded_breaths(simple_signal: EITData, method: type, n_excluded: int):
    breaths = BreathDetection().find_breaths(simple_signal.get_summed_impedance())
    result = method().apply(simple_signal)

    expected = breaths.intervals[1:] if n_excluded == 1 else breaths.intervals[1:-1]
    assert result.breath_values.intervals == expected
    assert result.breath_maps.intervals == expected


@pytest.mark.parametrize("method", ALL_METHODS)
def test_result_names(simple_signal: EITData, method: type):
    result = method().apply(simple_signal)
    label = method.__name__.removeprefix("Pendelluft").lower()

    assert result.breath_values.label == f"pendelluft_{label}_values"
    assert result.breath_values.name == f"Pendelluft values per breath as determined by {method.__name__}"
    if method is not PendelluftCornejo:
        assert result.breath_maps.label == f"pendelluft_{label}_maps"
        assert result.breath_maps.name == f"Pendelluft pixel maps as determined by {method.__name__}"


@pytest.mark.parametrize("method", ALL_METHODS)
def test_too_few_breaths_raises(signal_factory: Callable[..., EITData], method: type):
    signal = signal_factory(14, 10 / MINUTE, [[-0.75], [-0.25], [0.25], [0.75]], sample_frequency=20)
    assert len(BreathDetection().find_breaths(signal.get_summed_impedance())) == 1

    with pytest.raises(ValueError, match="Cannot calculate pendelluft with fewer than"):
        method().apply(signal)


@pytest.mark.parametrize("method", [PendelluftMenga, PendelluftSang])
@pytest.mark.parametrize("argument", ["breaths", "pixel_breaths"])
def test_provided_breaths_not_implemented(simple_signal: EITData, method: type, argument: str):
    breaths = BreathDetection().find_breaths(simple_signal.get_summed_impedance())
    with pytest.raises(NotImplementedError):
        method().apply(simple_signal, **{argument: breaths})


@pytest.mark.parametrize("method", [PendelluftAdler, PendelluftDFRIC])
def test_provided_breaths(simple_signal: EITData, method: type):
    summed_impedance = simple_signal.get_summed_impedance()
    breaths = BreathDetection().find_breaths(summed_impedance)
    pixel_breaths = PixelBreath(phase_correction_mode="phase shift").find_pixel_breaths(simple_signal, summed_impedance)

    expected = method().apply(simple_signal)
    for kwargs in (
        {"breaths": breaths},
        {"pixel_breaths": pixel_breaths},
        {"breaths": breaths, "pixel_breaths": pixel_breaths},
    ):
        result = method().apply(simple_signal, **kwargs)
        np.testing.assert_allclose(result.breath_values.values, expected.breath_values.values)
        assert result.breath_values.intervals == expected.breath_values.intervals

    with pytest.raises(ValueError, match="do not match"):
        method().apply(simple_signal, breaths=breaths[1:])
    with pytest.raises(ValueError, match="do not match"):
        method().apply(simple_signal, breaths=breaths[1:], pixel_breaths=pixel_breaths)


@pytest.mark.parametrize(
    ("ventral_shift", "dorsal_shift"),
    [
        pytest.param(0.0, 0.0, id="no shift"),
        pytest.param(-0.75, 0.75, id="ventral late"),
        pytest.param(-1.5, 0.0, id="ventral very late"),
        pytest.param(0.75, -0.75, id="dorsal late"),
    ],
)
def test_cornejo_values(signal_factory: Callable[..., EITData], ventral_shift: float, dorsal_shift: float):
    frequency = 10 / MINUTE
    time_shift = np.array([[ventral_shift], [ventral_shift], [dorsal_shift], [dorsal_shift]])
    signal = signal_factory(60, frequency, time_shift, sample_frequency=100)

    # A breath runs from one minimum of layer 4 to the next, where the dorsal phase goes from -pi to pi. Inspiration
    # ends at the maximum of layer 4, where the dorsal phase is 0.
    dorsal_phase = np.linspace(-np.pi, np.pi, 20_001)
    ventral = np.cos(dorsal_phase + 2 * np.pi * frequency * (ventral_shift - dorsal_shift))
    dorsal = np.cos(dorsal_phase)
    normalized_ventral = (ventral - ventral.min()) / (ventral.max() - ventral.min())
    normalized_dorsal = (dorsal - dorsal.min()) / (dorsal.max() - dorsal.min())
    inspiration = dorsal_phase <= 0
    difference = normalized_ventral[inspiration] - normalized_dorsal[inspiration]
    expected = np.mean(np.clip(difference, a_min=None, a_max=0))

    result = PendelluftCornejo().apply(signal)
    assert result.mean_value == pytest.approx(expected, abs=5e-3)
    np.testing.assert_allclose(result.breath_values.values, expected, atol=5e-3)


def test_cornejo_breaths(simple_signal: EITData):
    breaths = BreathDetection().find_breaths(simple_signal.get_summed_impedance())
    result = PendelluftCornejo().apply(simple_signal)

    assert result.breath_values.intervals == breaths.intervals[1:-1]
    assert result.mean_map is None
    assert result.breath_maps is None


@pytest.mark.parametrize(
    "regions",
    [
        pytest.param(
            {"dependent_region": "ventral", "nondependent_region": "dorsal", "breath_detection_region": "layer 1"},
            id="labels",
        ),
        pytest.param(
            {"dependent_region": "V", "nondependent_region": "D", "breath_detection_region": "L1"}, id="short"
        ),
        pytest.param(
            {
                "dependent_region": get_geometric_mask("ventral", shape=(4, 1)),
                "nondependent_region": get_geometric_mask("dorsal", shape=(4, 1)),
                "breath_detection_region": get_geometric_mask("layer 1", shape=(4, 1)),
            },
            id="masks",
        ),
    ],
)
def test_cornejo_custom_regions(signal_factory: Callable[..., EITData], regions: dict):
    # Mirroring the image vertically and swapping the regions should give the same result as the default regions
    time_shift = np.array([[-0.75], [-0.75], [0.75], [0.75]])
    signal = signal_factory(60, 10 / MINUTE, time_shift, sample_frequency=20)
    mirrored_signal = signal_factory(60, 10 / MINUTE, np.flip(time_shift, axis=0), sample_frequency=20)

    expected = PendelluftCornejo().apply(signal)
    result = PendelluftCornejo(**regions).apply(mirrored_signal)
    np.testing.assert_allclose(result.breath_values.values, expected.breath_values.values)
    assert result.mean_value == pytest.approx(expected.mean_value)


@pytest.mark.parametrize("field", ["dependent_region", "nondependent_region", "breath_detection_region"])
@pytest.mark.parametrize(
    ("region", "error", "match"),
    [
        pytest.param(
            get_geometric_mask("dorsal", shape=(8, 1)), ValueError, "does not match the shape", id="wrong shape"
        ),
        pytest.param("anatomical right", ValueError, "is not compatible", id="incompatible shape"),
        pytest.param("lateral", ValueError, "Unknown mask name", id="unknown name"),
        pytest.param(4, TypeError, "should be a string or PixelMask", id="wrong type"),
    ],
)
def test_cornejo_invalid_region(simple_signal: EITData, field: str, region: object, error: type, match: str):
    with pytest.raises(error, match=match):
        PendelluftCornejo(**{field: region}).apply(simple_signal)
