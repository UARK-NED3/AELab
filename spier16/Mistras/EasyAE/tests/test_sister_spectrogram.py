"""Synthetic calculation, plotting, and export checks for the acoustic sister notebook."""

import contextlib
import io
import json
import unittest
from unittest.mock import patch

import nbformat
import numpy as np

import test_pooled_spectrogram as shared


NOTEBOOK = shared.ROOT / "EasyAE_Hydrophone_combined_analysis.ipynb"
CELLS = {
    cell["id"]: "".join(cell["source"])
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
}


class SisterSpectrogramTests(unittest.TestCase):
    def setUp(self):
        self.source_cells = shared.CELLS
        override = patch.multiple(shared, NOTEBOOK=NOTEBOOK, CELLS=CELLS)
        override.start()
        self.addCleanup(override.stop)
        self.addCleanup(shared.plt.close, "all")
        self.helper = shared.PooledSpectrogramTests()

    def test_structure_and_source_settings(self):
        self.helper.test_notebook_structure_and_removed_helper()
        # Keep the migrated method and numerical/appearance settings in sync with the source.
        for cell_id in ("6f798326", "2431d6a9", "3994f259", "13e1e780", "718b5a48"):
            with self.subTest(cell=cell_id):
                self.assertEqual(CELLS[cell_id], self.source_cells[cell_id])
        imports = CELLS["31f09141"]
        for dependency in ("import operator", "sliding_window_view", "periodogram"):
            self.assertIn(dependency, imports)
        self.assertEqual(len(nbformat.read(NOTEBOOK, as_version=4).cells), 63)

    def test_calculations_against_reference(self):
        self.helper.test_hydrophone_calculation_matches_reference()
        signal = np.random.default_rng(231).normal(size=6003)
        signal[2000:2100] *= 20
        for mode in ("max", "mean"):
            for boundary in (None, "zeros"):
                with self.subTest(mode=mode, boundary=boundary):
                    namespace = shared.analysis_namespace()
                    namespace.update(trimmed_ae_data=np.column_stack(
                        (-1.25 + np.arange(len(signal)) / 48000, signal)), ae_sample_rate=48000)
                    source = CELLS["2431d6a9"].replace(
                        'ae_spectrogram_mode = "max"', f'ae_spectrogram_mode = "{mode}"')
                    source = source.replace('ae_spectrogram_time_bins = 1080',
                                            'ae_spectrogram_time_bins = 5')
                    source = source.replace('ae_spectrogram_boundary = None',
                                            f'ae_spectrogram_boundary = {boundary!r}')
                    with contextlib.redirect_stdout(io.StringIO()):
                        exec(compile(source, "sister-ae-calculation", "exec"), namespace)
                    frequencies, edges, powers = shared.explicit_reference(
                        signal, 48000, 1028, 514, 5, boundary, -1.25)
                    mask = frequencies <= namespace["max_freq_ae_spec"]
                    expected = 10 * np.log10(np.maximum(powers[mode][mask], np.finfo(float).tiny))
                    np.testing.assert_allclose(namespace["ae_time_edges"], edges)
                    np.testing.assert_array_equal(namespace["ae_masked_frequencies"], frequencies[mask])
                    np.testing.assert_allclose(namespace["ae_masked_Sxx_log"], expected)

    def test_all_acoustic_plots_and_powerpoint(self):
        from pptx import Presentation

        combinations = (("max", "mean", 5), ("mean", "max", 5),
                        ("mean", "mean", 5), ("max", "max", 1))
        with shared.temporary_output() as root:
            export_names = set()
            for ae_mode, hydro_mode, columns in combinations:
                with self.subTest(ae=ae_mode, hydrophone=hydro_mode, columns=columns):
                    output = root / f"{ae_mode}-{hydro_mode}-{columns}"
                    output.mkdir()
                    with contextlib.redirect_stdout(io.StringIO()):
                        namespace = self.helper.plotting_namespace(output, ae_mode, columns, hydro_mode)
                        for full_extent in (True, False):
                            namespace["plot_full_spectrogram_extent"] = full_extent
                            for cell_id in ("8f118892", "864e40af"):
                                shared.execute(cell_id, namespace)
                                figure = namespace["fig"]
                                self.helper.check_ae_image(figure, namespace)
                                self.helper.check_hydrophone_image(
                                    figure, namespace, filtered=cell_id == "864e40af")
                                images = [image for ax in figure.axes for image in ax.images]
                                self.assertEqual(images[0].get_clim(), (-110, -60))
                                self.assertEqual(images[1].get_clim(), (-140, -100))
                                shared.plt.close(figure)
                        for cell_id, sensor, filtered in (
                            ("ed14b472", "ae", False), ("485261d7", "ae", False),
                            ("34c11fa2", "hydrophone", False), ("37697a38", "hydrophone", True),
                            ("89d2034a", "hydrophone", False), ("26d86a1e", "hydrophone", True),
                        ):
                            shared.execute(cell_id, namespace)
                            if sensor == "ae":
                                self.helper.check_ae_image(namespace["fig"], namespace)
                            else:
                                self.helper.check_hydrophone_image(namespace["fig"], namespace, filtered)
                            shared.plt.close(namespace["fig"])
                        # Generate the real RMS comparison used by the sister notebook's deck.
                        shared.execute("1b5b02a4", namespace)
                        shared.plt.close(namespace["fig"])
                        namespace["input"] = lambda prompt: "y"
                        shared.execute("ca1c0ff8", namespace)
                    deck = namespace["pptx_path"]
                    self.assertTrue(deck.is_file())
                    self.assertIn(f"_hydSpec_{hydro_mode}.pptx", deck.name)
                    self.assertNotIn(deck.name, export_names)
                    export_names.add(deck.name)
                    self.assertEqual(len(Presentation(deck).slides), 3)
                    for key, suffix, token in (
                        ("ae_spectrogram_path", "ae_spectrogram_suffix", f"aeSpec_{ae_mode}_n1028"),
                        ("hp_hydrophone_spectrogram_path", "hydro_spectrogram_suffix",
                         f"hydSpec_{hydro_mode}_n1024"),
                    ):
                        self.assertTrue(namespace[key].is_file())
                        # Long Windows paths abbreviate the filename and append a hash.
                        self.assertIn(token, namespace[suffix]())
                        self.assertLessEqual(len(str(namespace[key])), 240)


if __name__ == "__main__":
    unittest.main()
