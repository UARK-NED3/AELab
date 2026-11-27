"""Check CSV selection and the notebook's actual line styles and filled regions.

Run with: python -B -m unittest discover -s spier16/Figures/tests -v
"""

import json
from pathlib import Path
import shutil
import uuid
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NOTEBOOK = Path(__file__).resolve().parents[1] / "floating_pd_spectral_comparision_figures.ipynb"
CELLS = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
STYLES = {
    160: ("#0072B2", "-"),
    273: ("#E69F00", "--"),
    275: ("#009E73", "-."),
}


def execute_cell(index, namespace):
    exec(compile("".join(CELLS[index]["source"]), f"{NOTEBOOK.name}:cell-{index}", "exec"), namespace)


class SpectralComparisonTests(unittest.TestCase):
    def setUp(self):
        self.namespace = {}
        execute_cell(1, self.namespace)
        self.folder = NOTEBOOK.parent / "tests" / f".spectra-{uuid.uuid4().hex}"
        self.folder.mkdir()
        self.addCleanup(self.remove_fixture)
        self.namespace.update(
            DATA_DIR=self.folder, SELECTED_TESTS=(160, 273), TWO_CURVE_MODE=True,
            SPECTRAL_SHADING_MODE="between",
            TEST_STYLES={number: {"color": color, "linestyle": linestyle}
                         for number, (color, linestyle) in STYLES.items()},
        )
        self.files = {}
        for number, power in ((160, [2, 2, 2, 2, 2]),
                              (273, [4, 4, 1, 1, 4]),
                              (275, [1, 1, 4, 4, 1])):
            self.files[number] = self.write_spectrum(number, power)
        show_patch = patch.object(plt, "show")
        show_patch.start()
        self.addCleanup(show_patch.stop)
        self.addCleanup(plt.close, "all")

    def remove_fixture(self):
        # Confine recursive cleanup to this test's newly created fixture directory.
        fixture = self.folder.resolve()
        self.assertEqual(fixture.parent, Path(__file__).resolve().parent)
        self.assertTrue(fixture.name.startswith(".spectra-"))
        shutil.rmtree(fixture)

    def write_spectrum(self, number, power, suffix="fixture"):
        path = self.folder / f"PD-acoustic{number}_psd_output_{suffix}.csv"
        pd.DataFrame({
            "Frequency (Hz)": np.linspace(0, 200_000, len(power)),
            "Power Spectral Density": power,
            "Power Spectral Density (dB)": 10 * np.log10(power),
        }).to_csv(path, index=False)
        return path

    def render(self):
        for index in (2, 3, 5, 6, 8):
            execute_cell(index, self.namespace)

    def assert_fill(self, ax, x, y, color):
        fills = [
            collection for collection in ax.collections
            if any(path.contains_point((x, y)) for path in collection.get_paths())
        ]
        self.assertEqual(len(fills), 1, f"Expected one fill at frequency {x} kHz")
        np.testing.assert_allclose(fills[0].get_facecolor()[0, :3], mcolors.to_rgb(color))

    def assert_plot_identity(self, selected_numbers):
        ns = self.namespace
        colors = [STYLES[number][0] for number in selected_numbers]
        for ax in (ns["ax"], ns["normalized_ax"]):
            self.assertEqual(len(ax.lines), len(selected_numbers))
            for line, number in zip(ax.lines, selected_numbers):
                color, linestyle = STYLES[number]
                np.testing.assert_allclose(mcolors.to_rgba(line.get_color()), mcolors.to_rgba(color))
                self.assertEqual(line.get_linestyle(), linestyle)
                self.assertTrue(line.get_label().startswith(ns["TEST_LABELS"][number]))
            if not ns["TWO_CURVE_MODE"]:
                self.assertEqual(len(ax.collections), 0)
                continue
            for x in (25, 125):
                first, second = [np.interp(x, *line.get_data()) for line in ax.lines]
                self.assert_fill(ax, x, (first + second) / 2,
                                 colors[0] if first > second else colors[1])

        if not ns["TWO_CURVE_MODE"]:
            self.assertIsNone(ns["difference_ax"])
            self.assertIsNone(ns["difference_data"])
            return
        difference = ns["difference_ax"].lines[0]
        for x in (25, 125):
            delta = np.interp(x, *difference.get_data())
            self.assertNotEqual(delta, 0)
            self.assert_fill(ns["difference_ax"], x, delta / 2,
                             colors[1] if delta > 0 else colors[0])

    def test_requested_pairs_keep_styles_even_when_reversed(self):
        for pair in ((160, 273), (273, 275), (160, 275), (273, 160), (275, 273), (275, 160)):
            with self.subTest(pair=pair):
                self.namespace["SELECTED_TESTS"] = pair
                self.render()
                self.assertEqual(list(self.namespace["spectra"]), [self.files[n].stem for n in pair])
                self.assert_plot_identity(pair)
                plt.close("all")

    def test_difference_and_shading_in_every_scale_and_normalization_mode(self):
        self.namespace["SELECTED_TESTS"] = (273, 275)
        for normalized in (False, True):
            for scale in ("db", "linear"):
                with self.subTest(normalized=normalized, scale=scale):
                    self.namespace.update(DIFFERENCE_USE_NORMALIZED=normalized, DIFFERENCE_SCALE=scale)
                    self.render()
                    self.assert_plot_identity((273, 275))
                    source = self.namespace["normalized_ax" if normalized else "ax"]
                    values = [line.get_ydata() for line in source.lines]
                    if scale == "linear":
                        values = [10 ** (value / 10) for value in values]
                    np.testing.assert_allclose(
                        self.namespace["difference_values"], values[1] - values[0], atol=1e-14,
                    )
                    plt.close("all")

    def test_overlay_mode_supports_one_two_or_three_selected_tests(self):
        for selection in ((275,), (275, 160), (275, 160, 273)):
            with self.subTest(selection=selection):
                self.namespace.update(SELECTED_TESTS=selection, TWO_CURVE_MODE=False)
                self.render()
                self.assert_plot_identity(selection)
                plt.close("all")

    def test_unselected_files_are_not_loaded_or_normalized(self):
        # Neither invalid data nor a missing style in an unselected file should matter.
        (self.folder / "PD-acoustic999_psd_output_invalid.csv").write_text("invalid,header\n1,2\n")
        (self.folder / "PD-acoustic999backup_psd_output_invalid.csv").write_text("invalid\n")
        self.render()
        expected = [self.files[160].stem, self.files[273].stem]
        self.assertEqual(list(self.namespace["spectra"]), expected)
        self.assertEqual(list(self.namespace["normalized_spectra"]), expected)
        self.assert_plot_identity((160, 273))

    def test_missing_selected_file_is_an_error(self):
        self.namespace["SELECTED_TESTS"] = (160, 999)
        with self.assertRaisesRegex(FileNotFoundError, "999"):
            execute_cell(2, self.namespace)

    def test_missing_style_is_an_error_before_reading_data(self):
        missing = self.folder / "PD-acoustic999_psd_output_invalid.csv"
        missing.write_text("invalid,header\n1,2\n")
        self.namespace["SELECTED_TESTS"] = (160, 999)
        with self.assertRaisesRegex(ValueError, "TEST_STYLES.*999"):
            execute_cell(2, self.namespace)

    def test_ambiguous_test_number_requires_exact_filename(self):
        alternate = self.write_spectrum(160, [1, 1, 4, 4, 1], suffix="alternate")
        with self.assertRaisesRegex(ValueError, "[Aa]mbiguous"):
            execute_cell(2, self.namespace)
        self.namespace["SELECTED_TESTS"] = (alternate.name, self.files[273].stem)
        self.render()
        self.assertEqual(list(self.namespace["spectra"]), [alternate.stem, self.files[273].stem])
        self.assert_plot_identity((160, 273))

    def test_duplicate_selection_is_an_error(self):
        for selection in ((160, 160), (160, self.files[160].name)):
            with self.subTest(selection=selection):
                self.namespace["SELECTED_TESTS"] = selection
                with self.assertRaisesRegex(ValueError, "[Dd]uplicate"):
                    execute_cell(2, self.namespace)

    def test_two_curve_mode_requires_exactly_two_selections(self):
        for selection in ((160,), (160, 273, 275)):
            with self.subTest(selection=selection):
                self.namespace["SELECTED_TESTS"] = selection
                with self.assertRaisesRegex(ValueError, "exactly two"):
                    execute_cell(2, self.namespace)

    def test_invalid_or_empty_selection_is_an_error(self):
        for selection in (None, (), "160,273", 160, (160, None)):
            with self.subTest(selection=selection):
                self.namespace["SELECTED_TESTS"] = selection
                with self.assertRaises(ValueError):
                    execute_cell(2, self.namespace)

    def test_shading_can_be_disabled_without_disabling_difference(self):
        self.namespace.update(SPECTRAL_SHADING_MODE="none", SHADE_DIFFERENCE=False)
        self.render()
        for name in ("ax", "normalized_ax", "difference_ax"):
            self.assertEqual(len(self.namespace[name].collections), 0)
        self.assertIsNotNone(self.namespace["difference_data"])

    def test_under_curve_shading_preserves_limits_and_colors(self):
        for limits in (None, (-3, 9), (None, 10)):
            with self.subTest(limits=limits):
                self.namespace.update(SPECTRAL_SHADING_MODE="none", PSD_Y_LIMITS=limits)
                self.render()
                expected_limits = {name: self.namespace[name].get_ylim()
                                   for name in ("ax", "normalized_ax")}
                self.namespace["SPECTRAL_SHADING_MODE"] = "under"
                self.render()
                for name in ("ax", "normalized_ax"):
                    ax = self.namespace[name]
                    np.testing.assert_allclose(ax.get_ylim(), expected_limits[name])
                    self.assertEqual(len(ax.collections), len(ax.lines))
                    for fill, line in zip(ax.collections, ax.lines):
                        np.testing.assert_allclose(fill.get_facecolor()[0, :3],
                                                   mcolors.to_rgb(line.get_color()))
                        bottom = ax.get_ylim()[0]
                        self.assertAlmostEqual(min(path.vertices[:, 1].min()
                                                   for path in fill.get_paths()), bottom)
                        height = np.interp(25, *line.get_data())
                        self.assertTrue(any(path.contains_point((25, (bottom + height) / 2))
                                            for path in fill.get_paths()))
                plt.close("all")

    def test_under_curve_shading_works_outside_two_curve_mode(self):
        for selection in ((160,), (160, 273, 275)):
            with self.subTest(selection=selection):
                self.namespace.update(SELECTED_TESTS=selection, TWO_CURVE_MODE=False,
                                      SPECTRAL_SHADING_MODE="under")
                self.render()
                for name in ("ax", "normalized_ax"):
                    self.assertEqual(len(self.namespace[name].collections), len(selection))
                self.assertIsNone(self.namespace["difference_ax"])
                plt.close("all")

    def test_spectral_and_difference_shading_are_independent(self):
        self.namespace.update(SPECTRAL_SHADING_MODE="none", SHADE_DIFFERENCE=True)
        self.render()
        self.assertEqual(len(self.namespace["ax"].collections), 0)
        self.assertEqual(len(self.namespace["normalized_ax"].collections), 0)
        self.assertEqual(len(self.namespace["difference_ax"].collections), 2)
        self.namespace.update(SPECTRAL_SHADING_MODE="under", SHADE_DIFFERENCE=False)
        self.render()
        self.assertEqual(len(self.namespace["ax"].collections), 2)
        self.assertEqual(len(self.namespace["normalized_ax"].collections), 2)
        self.assertEqual(len(self.namespace["difference_ax"].collections), 0)

    def test_invalid_spectral_shading_mode_is_an_error(self):
        self.namespace["SPECTRAL_SHADING_MODE"] = "typo"
        execute_cell(2, self.namespace)
        with self.assertRaisesRegex(ValueError, "SPECTRAL_SHADING_MODE"):
            execute_cell(3, self.namespace)

    def test_under_curve_shading_keeps_zero_power_gaps(self):
        self.namespace["SPECTRAL_SHADING_MODE"] = "under"
        execute_cell(2, self.namespace)
        execute_cell(5, self.namespace)
        spectrum = next(iter(self.namespace["normalized_spectra"].values()))
        spectrum.loc[2, "Normalized PSD (1/Hz)"] = 0
        execute_cell(6, self.namespace)
        fill = self.namespace["normalized_ax"].collections[0]
        self.assertEqual(len(fill.get_paths()), 2)
        self.assertTrue(all(np.isfinite(path.vertices).all() for path in fill.get_paths()))

    def test_disabling_mode_clears_previous_difference_results(self):
        self.render()
        self.assertIsNotNone(self.namespace["difference_data"])
        self.namespace["TWO_CURVE_MODE"] = False
        execute_cell(8, self.namespace)
        self.assertIsNone(self.namespace["difference_data"])
        self.assertIsNone(self.namespace["difference_ax"])

    def test_plot_text_has_no_curve_numbers_or_reference_language(self):
        self.render()
        for name in ("ax", "normalized_ax", "difference_ax"):
            ax = self.namespace[name]
            text = " ".join([ax.get_title(), ax.get_xlabel(), ax.get_ylabel()]
                            + [line.get_label() for line in ax.lines]).lower()
            for term in ("curve 1", "curve 2", "reference"):
                self.assertNotIn(term, text)


if __name__ == "__main__":
    unittest.main()
