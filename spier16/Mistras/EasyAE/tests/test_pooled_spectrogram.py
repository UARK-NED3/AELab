"""Focused numerical and synthetic plotting checks for the combined notebook.

Run with the notebook's ned3 Python:
    python -m unittest discover -s spier16/Mistras/EasyAE/tests -v

No acquisition files or interactive input are required. Set
AELAB_SPECTROGRAM_TEST_OUTPUT to retain generated figures/decks for inspection.
"""

import ast
import contextlib
import hashlib
import io
import json
import operator
import os
from pathlib import Path
import shutil
import unittest
import uuid

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
import nbformat
import numpy as np
from numpy.lib.stride_tricks import as_strided, sliding_window_view
from scipy.signal import get_window, periodogram, spectrogram


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "EasyAE_Hydrophone_MPD_DC_combined_analysis.ipynb"
CELLS = {
    cell["id"]: "".join(cell["source"])
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
}


@contextlib.contextmanager
def temporary_output():
    # Use normal workspace-directory permissions, including in managed Windows runs.
    output = ROOT / f".spectrogram-test-{uuid.uuid4().hex}"
    output.mkdir()
    try:
        yield output
    finally:
        if output.resolve().parent != ROOT:
            raise RuntimeError("Unexpected test cleanup path")
        shutil.rmtree(output)


def execute(cell_id, namespace):
    exec(compile(CELLS[cell_id], f"{NOTEBOOK.name}:{cell_id}", "exec"), namespace)


def definitions(cell_id, namespace):
    tree = ast.parse(CELLS[cell_id])
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    exec(compile(tree, f"{NOTEBOOK.name}:{cell_id}", "exec"), namespace)


def analysis_namespace():
    namespace = dict(np=np, operator=operator, get_window=get_window,
                     periodogram=periodogram, sliding_window_view=sliding_window_view,
                     as_strided=as_strided)
    definitions("6f798326", namespace)
    return namespace


def explicit_reference(signal, fs, nperseg, noverlap, n_columns, boundary, offset):
    """Materialize individual windows and pool them without the batching code."""
    nperseg = min(nperseg, len(signal))
    hop = nperseg - noverlap
    half = nperseg // 2
    if boundary == "zeros":
        centers = np.arange(0, len(signal), hop)
        edges_samples = np.linspace(0, len(signal), min(n_columns, len(centers)) + 1)
    else:
        starts = np.arange(0, len(signal) - nperseg + 1, hop)
        centers = starts + half
        edges_samples = np.linspace(centers[0] - hop / 2, centers[-1] + hop / 2,
                                   min(n_columns, len(centers)) + 1)
    powers = []
    for center in centers:
        indices = np.arange(center - half, center - half + nperseg)
        window = np.zeros(nperseg)
        valid = (indices >= 0) & (indices < len(signal))
        window[valid] = signal[indices[valid]]
        frequencies, power = periodogram(window, fs=fs, window="hann",
                                         detrend="constant", scaling="density")
        powers.append(power)
    powers = np.asarray(powers)
    result = {mode: [] for mode in ("mean", "max")}
    for left, right in zip(edges_samples[:-1], edges_samples[1:]):
        selected = powers[(centers >= left) & (centers < right)]
        result["mean"].append(selected.mean(axis=0))
        result["max"].append(selected.max(axis=0))
    return frequencies, offset + edges_samples / fs, {
        mode: np.asarray(values).T for mode, values in result.items()
    }


class PooledSpectrogramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compute = staticmethod(analysis_namespace()["compute_spectrogram"])

    def test_reference_and_batch_invariance(self):
        signal = np.random.default_rng(42).normal(size=5003)
        for window_length in (64, 65):
            for boundary in (None, "zeros"):
                expected_f, expected_edges, expected = explicit_reference(
                    signal, 1024, window_length, 23, 13, boundary, -2.25)
                for batch_size in (1, 7, 128):
                    with self.subTest(nperseg=window_length, boundary=boundary,
                                      batch_size=batch_size):
                        frequencies, edges, pooled = self.compute(
                            signal, 1024, nperseg=window_length, noverlap=23,
                            n_time_bins=13, batch_size=batch_size,
                            boundary=boundary, time_offset=-2.25)
                        np.testing.assert_array_equal(frequencies, expected_f)
                        np.testing.assert_allclose(edges, expected_edges)
                        for mode in expected:
                            np.testing.assert_allclose(pooled[mode], expected[mode],
                                                       rtol=2e-13, atol=1e-16)
                        self.assertTrue(np.all(pooled["max"] >= pooled["mean"] - 1e-15))

    def test_transient_in_old_stride_gap_is_retained(self):
        signal = np.zeros(32768)
        signal[2048:2112] = np.sin(2 * np.pi * 512 * np.arange(64) / 4096)
        old_step = len(signal) // 8
        old_windows = sliding_window_view(signal, 256)[::old_step]
        self.assertFalse(np.any(old_windows))
        frequencies, edges, pooled = self.compute(signal, 4096, nperseg=256,
                                                  n_time_bins=8, batch_size=3)
        column = np.searchsorted(edges, 2080 / 4096, side="right") - 1
        row = np.argmin(abs(frequencies - 512))
        self.assertGreater(pooled["max"][row, column], 1e-4)
        self.assertGreater(pooled["max"][row, column], pooled["mean"][row, column])
        _, coarse_edges, coarse = self.compute(signal, 4096, nperseg=256, n_time_bins=1)
        self.assertEqual(coarse["max"].shape[1], 1)
        self.assertEqual(len(coarse_edges), 2)
        np.testing.assert_array_equal(coarse["max"][:, 0], pooled["max"].max(axis=1))

    def test_short_silent_signal_and_time_offset(self):
        frequencies, edges, pooled = self.compute(np.zeros(7), 8, nperseg=4096,
                                                  n_time_bins=1080, time_offset=-3)
        self.assertEqual(pooled["max"].shape, (4, 1))
        self.assertEqual(len(edges), 2)
        self.assertEqual(len(frequencies), 4)
        for power in pooled.values():
            db = 10 * np.log10(np.maximum(power, np.finfo(power.dtype).tiny))
            self.assertTrue(np.isfinite(db).all())
        _, unshifted, _ = self.compute(np.zeros(7), 8, nperseg=4096)
        np.testing.assert_allclose(edges, unshifted - 3)

    def test_padded_boundary_bursts(self):
        signal = np.zeros(103)
        signal[[0, -1]] = 1
        for boundary in (None, "zeros"):
            with self.subTest(boundary=boundary):
                _, expected_edges, expected = explicit_reference(
                    signal, 100, 32, 16, 4, boundary, 0)
                _, edges, pooled = self.compute(signal, 100, nperseg=32, n_time_bins=4,
                                                boundary=boundary)
                np.testing.assert_allclose(edges, expected_edges)
                np.testing.assert_allclose(pooled["max"], expected["max"])
                if boundary == "zeros":
                    np.testing.assert_allclose(edges[[0, -1]], [0, len(signal) / 100])
                    self.assertGreater(pooled["max"][:, 0].sum(), 0)
                    self.assertGreater(pooled["max"][:, -1].sum(), 0)

    def test_invalid_inputs(self):
        for signal, fs, kwargs in [([], 1, {}), (np.ones((2, 2)), 1, {}),
                                  ([1j, 2j], 1, {}), ([1, 2], 0, {}),
                                  ([1, np.nan], 1, {}), ([1, np.inf], 1, {}),
                                  ([1, 2], 1, {"modes": "median"}),
                                  ([1, 2], 1, {"n_time_bins": 0}),
                                  ([1, 2], 1, {"noverlap": 2}),
                                  ([1, 2], 1, {"boundary": "reflect"})]:
            with self.subTest(signal=signal, fs=fs, kwargs=kwargs):
                with self.assertRaises(ValueError):
                    self.compute(np.asarray(signal), fs, **kwargs)

    def test_notebook_structure_and_removed_helper(self):
        notebook = nbformat.read(NOTEBOOK, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                compile(cell.source, f"cell:{cell.id}", "exec")
                for obsolete in ("spectrogram_strided_batched", "ae_spectrogram_step",
                                 "ae_spectrogram_nperseg"):
                    self.assertNotIn(obsolete, cell.source)

    def test_electrical_bounds_and_event_selection(self):
        namespace = dict(np=np,
                         trimmed_lvm_data=np.array([[-1, 0], [12, 0]]),
                         trimmed_ae_data=np.array([[2, 0], [10, 0]]),
                         start_time_mask=None, end_time_mask=None,
                         trim_to_same_duration=False)
        definitions("2d7e73a2", namespace)
        self.assertEqual(namespace["electrical_plot_bounds"](), (-1, 12))
        namespace["trim_to_same_duration"] = True
        self.assertEqual(namespace["electrical_plot_bounds"](), (-1, 10))
        namespace.update(start_time_mask=3, end_time_mask=8)
        bounds = namespace["electrical_plot_bounds"]()
        self.assertEqual(bounds, (3, 8))
        raw_times = np.arange(-2, 15, dtype=float)
        selection = namespace["electrical_event_slice"](raw_times, 1.5, bounds)
        shifted = raw_times + 1.5
        np.testing.assert_array_equal(shifted[selection], shifted[(shifted >= 3) & (shifted <= 8)])

    def test_export_names_track_analysis_settings(self):
        namespace = dict(np=np, max_freq_ae_spec=200e3, nperseg_ae_spec=4096,
                         ae_spectrogram_time_bins=1080, ae_spectrogram_mode="max",
                         ae_spectrogram_boundary=None,
                         min_ae_spectrogram_value_ctrl=-145,
                         max_ae_spectrogram_value_ctrl=-110)
        definitions("d6fbd51c", namespace)
        names = {namespace["ae_spectrogram_suffix"]()}
        for key, value in (("ae_spectrogram_mode", "mean"),
                           ("ae_spectrogram_boundary", "zeros"),
                           ("nperseg_ae_spec", 8192),
                           ("ae_spectrogram_time_bins", 540)):
            namespace[key] = value
            name = namespace["ae_spectrogram_suffix"]()
            self.assertNotIn(name, names)
            names.add(name)

    def test_hydrophone_calculation_matches_reference(self):
        rng = np.random.default_rng(57)
        for samples in (6003, 7):
            raw = rng.normal(size=samples) if samples > 7 else np.zeros(samples)
            filtered = raw * 0.3
            for mode in ("mean", "max"):
                for boundary in (None, "zeros"):
                    with self.subTest(samples=samples, mode=mode, boundary=boundary):
                        namespace = analysis_namespace()
                        namespace.update(
                            hydrophone_sample_rate=24000,
                            trimmed_lvm_data=np.column_stack((-2 + np.arange(samples) / 24000, raw)),
                            trimmed_high_pass_lvm_data=np.column_stack((3 + np.arange(samples) / 24000, filtered)),
                            ae_spectrogram_mode="mean" if mode == "max" else "max",
                        )
                        ae_mode = namespace["ae_spectrogram_mode"]
                        source = CELLS["3994f259"].replace(
                            'hydrophone_spectrogram_mode = "max"',
                            f'hydrophone_spectrogram_mode = "{mode}"')
                        source = source.replace('hydrophone_spectrogram_time_bins = 1080',
                                                'hydrophone_spectrogram_time_bins = 5')
                        source = source.replace('hydrophone_spectrogram_boundary = None',
                                                f'hydrophone_spectrogram_boundary = {boundary!r}')
                        with contextlib.redirect_stdout(io.StringIO()):
                            exec(compile(source, "hydrophone-calculation", "exec"), namespace)
                        self.assertEqual(namespace["ae_spectrogram_mode"], ae_mode)
                        for prefix, signal, offset in (("hydrophone", raw, -2),
                                                        ("hydrophone_hp", filtered, 3)):
                            length = min(1024, samples)
                            frequencies, edges, powers = explicit_reference(
                                signal, 24000, length, length // 2, 5, boundary, offset)
                            mask = frequencies <= namespace["max_freq_hydro_spec"]
                            expected = 10 * np.log10(np.maximum(powers[mode][mask], np.finfo(float).tiny))
                            np.testing.assert_allclose(namespace[prefix + "_time_edges"], edges)
                            np.testing.assert_allclose(namespace[prefix + "_masked_frequencies"], frequencies[mask])
                            np.testing.assert_allclose(namespace[prefix + "_masked_Sxx_log"], expected)

    def test_all_ae_figures_and_powerpoint(self):
        retained = os.environ.get("AELAB_SPECTROGRAM_TEST_OUTPUT")
        output_context = (contextlib.nullcontext(retained) if retained else
                          temporary_output())
        with output_context as tmp:
            root = Path(retained).resolve() if retained else Path(tmp)
            names = set()
            for mode, hydro_mode, columns in (("max", "mean", 1080),
                                              ("mean", "max", 1080),
                                              ("mean", "mean", 1080),
                                              ("max", "max", 1)):
                with self.subTest(mode=mode, hydro_mode=hydro_mode, columns=columns):
                    output = root / f"{mode}-{hydro_mode}-{columns}"
                    output.mkdir(parents=True, exist_ok=True)
                    with contextlib.redirect_stdout(io.StringIO()):
                        namespace = self.plotting_namespace(output, mode, columns, hydro_mode)
                        self.exercise_figures(namespace)
                        filename = (namespace["ae_spectrogram_suffix"](),
                                    namespace["hydro_spectrogram_suffix"]())
                        self.assertNotIn(filename, names)
                        names.add(filename)
                        namespace["input"] = lambda prompt: "y"
                        execute("ca1c0ff8", namespace)
                    from pptx import Presentation
                    self.assertTrue(namespace["pptx_path"].is_file())
                    self.assertIn(f"_hydSpec_{hydro_mode}.pptx", namespace["pptx_path"].name)
                    self.assertEqual(len(Presentation(namespace["pptx_path"]).slides), 6)
                    plt.close("all")

    def plotting_namespace(self, output, mode, columns, hydro_mode="max"):
        namespace = analysis_namespace()
        t = 0.03 + np.arange(25000) / 48000
        signal = 1e-5 * np.sin(2 * np.pi * 6000 * t)
        signal[10000:10100] *= 10
        hydro_t = -0.02 + np.arange(19000) / 24000
        hydro_signal = 1e-3 * np.sin(2 * np.pi * 3000 * hydro_t)
        hydro_signal[7000:7100] *= 20
        # Different filtered coverage catches accidental reuse of raw image extents.
        hydro_hp = np.column_stack((hydro_t[1000:-500], hydro_signal[1000:-500] * 0.5))
        namespace.update(
            plt=plt, mticker=mticker, MaxNLocator=MaxNLocator, spectrogram=spectrogram,
            AutoMinorLocator=AutoMinorLocator, hashlib=hashlib, Path=Path,
            trimmed_ae_data=np.column_stack((t, signal)), ae_sample_rate=48000,
            trimmed_lvm_data=np.column_stack((hydro_t, hydro_signal)),
            trimmed_high_pass_lvm_data=hydro_hp,
            hydrophone_sample_rate=24000, cutoff_freq=1000,
            start_time_mask=None, end_time_mask=None, trim_to_same_duration=False,
            plot_full_spectrogram_extent=True, ae_synced_on_peak=True,
            lvm_stem="synthetic", lvm_path=output / "synthetic.lvm", img_dir=output,
            figure_dpi=60, label_size=10, tick_size=9,
            dc_voltage_time_raw=np.linspace(-0.1, 1, 100),
            dc_voltage_kv_raw=np.linspace(0, 20, 100),
            pd_time_s_raw=np.array([0.1, 0.2, 0.3]),
            pd_charge_pc_raw=np.array([-1.0, 0.5, 2.0]), pd_hexbin_cache={},
            ae_window_duration=0.01,
            ae_rms_times=t[::480], ae_rms_values=np.full(len(t[::480]), 1e-5),
            hydrophone_window_duration=0.01,
            hydrophone_rms_times=hydro_t[::240],
            hydrophone_rms_values=np.full(len(hydro_t[::240]), 1e-3),
            hydrophone_rms_times_hp=hydro_hp[::240, 0],
            hydrophone_rms_values_hp=np.full(len(hydro_hp[::240]), 5e-4),
        )
        definitions("6dea21d3", namespace)
        definitions("d6fbd51c", namespace)
        # Override just the settings in the real calculation cell, then execute it.
        source = CELLS["2431d6a9"].replace('ae_spectrogram_mode = "max"',
                                          f'ae_spectrogram_mode = "{mode}"')
        source = source.replace('ae_spectrogram_time_bins = 1080',
                                f'ae_spectrogram_time_bins = {columns}')
        exec(compile(source, "synthetic-ae-calculation", "exec"), namespace)
        execute("13e1e780", namespace)
        source = CELLS["3994f259"].replace('hydrophone_spectrogram_mode = "max"',
                                          f'hydrophone_spectrogram_mode = "{hydro_mode}"')
        source = source.replace('hydrophone_spectrogram_time_bins = 1080',
                                f'hydrophone_spectrogram_time_bins = {columns}')
        exec(compile(source, "synthetic-hydrophone-calculation", "exec"), namespace)
        self.assertEqual(namespace["ae_spectrogram_mode"], mode)
        self.assertEqual(namespace["hydrophone_spectrogram_mode"], hydro_mode)
        execute("718b5a48", namespace)
        if "2d7e73a2" in CELLS:
            preview_definitions = CELLS["2d7e73a2"].split("\nalignment_status =")[0]
            exec(compile(preview_definitions, "preview-definitions", "exec"), namespace)
            execute("dc-stacked-helper", namespace)
        return namespace

    def check_ae_image(self, figure, namespace):
        images = [image for ax in figure.axes for image in ax.images
                  if image.get_array().shape == namespace["ae_masked_Sxx_log"].shape]
        self.assertEqual(len(images), 1)
        image = images[0]
        self.assertEqual(image.get_interpolation(), namespace["ae_spectrogram_interpolation"])
        np.testing.assert_array_equal(image.get_array(), namespace["ae_masked_Sxx_log"])
        np.testing.assert_array_equal(image.get_extent()[:2], namespace["ae_time_edges"][[0, -1]])
        self.assertTrue((image.axes.get_title(loc="left") or image.axes.get_title())
                        .startswith(namespace["ae_spectrogram_title"]))
        self.assertTrue(any(ax.get_ylabel() == namespace["ae_spectrogram_power_label"]
                            for ax in figure.axes))
        # Electrical bounds can extend beyond the image; its data extent must stay intact.
        return image

    def check_hydrophone_image(self, figure, namespace, filtered=False):
        prefix = "hydrophone_hp" if filtered else "hydrophone"
        images = [image for ax in figure.axes for image in ax.images
                  if (image.axes.get_title(loc="left") or image.axes.get_title())
                  .startswith(namespace["hydrophone_spectrogram_title"])]
        self.assertEqual(len(images), 1)
        image = images[0]
        np.testing.assert_array_equal(image.get_array(), namespace[prefix + "_masked_Sxx_log"])
        np.testing.assert_array_equal(image.get_extent()[:2],
                                      namespace[prefix + "_time_edges"][[0, -1]])
        self.assertEqual(image.get_interpolation(), namespace["hydrophone_spectrogram_interpolation"])
        self.assertTrue(any(ax.get_ylabel() == namespace["hydrophone_spectrogram_power_label"]
                            for ax in figure.axes))

    def exercise_figures(self, namespace):
        preview, _, _ = namespace["plot_dc_combined_preview"](0)
        image = self.check_ae_image(preview, namespace)
        self.check_hydrophone_image(preview, namespace)
        self.assertLess(image.axes.get_xlim()[0], image.get_extent()[0])
        namespace["dc_combined_path"] = namespace["save_figure"](
            preview, namespace["figure_suffix"]("Preview", namespace["trimmed_ae_data"],
                                               include_ae_spec=True), "combined", includes_ae=True)
        plt.close(preview)
        for sensor, path_name in (("ae", "ae_dc_pd_combined_path"),
                                  ("hydrophone", "hydrophone_dc_pd_combined_path")):
            figure = namespace["plot_dc_stacked_combined"](sensor)
            if sensor == "ae":
                self.check_ae_image(figure, namespace)
            else:
                self.check_hydrophone_image(figure, namespace)
            namespace[path_name] = namespace["save_figure"](figure, sensor + "_stack", "combined")
            plt.close(figure)
        for cell_id in ("ed14b472", "8f118892", "864e40af", "485261d7"):
            execute(cell_id, namespace)
            self.check_ae_image(namespace["fig"], namespace)
            if cell_id in ("8f118892", "864e40af"):
                self.check_hydrophone_image(namespace["fig"], namespace,
                                           filtered=cell_id == "864e40af")
            plt.close(namespace["fig"])
        # Exercise both full-extent choices without changing the AE image geometry.
        namespace["plot_full_spectrogram_extent"] = False
        for cell_id in ("8f118892", "864e40af"):
            execute(cell_id, namespace)
            self.check_ae_image(namespace["fig"], namespace)
            self.check_hydrophone_image(namespace["fig"], namespace,
                                       filtered=cell_id == "864e40af")
            plt.close(namespace["fig"])
        for cell_id, filtered in (("34c11fa2", False), ("37697a38", True),
                                  ("89d2034a", False), ("26d86a1e", True)):
            execute(cell_id, namespace)
            self.check_hydrophone_image(namespace["fig"], namespace, filtered=filtered)
            plt.close(namespace["fig"])
        # The unchanged RMS comparison only needs a saved image for export wiring.
        namespace["hp_ae_amplitude_comparative_path"] = namespace["hydrophone_dc_pd_combined_path"]


if __name__ == "__main__":
    unittest.main()
