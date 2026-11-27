Implementation plan: pooled AE spectrograms in the combined DC notebook
=====================================================================

Replace `spectrogram_strided_batched()` in [EasyAE_Hydrophone_MPD_DC_combined_analysis.ipynb](EasyAE_Hydrophone_MPD_DC_combined_analysis.ipynb) with `compute_spectrogram()` from [EasyAE_Analysis_v4.ipynb](EasyAE_Analysis_v4.ipynb). Default the combined notebook to max pooling, with mean pooling available through a setting. Keep the existing acoustic selection, synchronization, hydrophone calculations, RMS analysis, and electrical analysis.

Implementation status (2026-11-05): steps 1?3 were reviewed and the copied helper matches v4. The combined notebook now implements the remaining plotting, export naming, documentation, and memory changes with a 4096-sample window. Numerical checks, synthetic figure generation, and the optional PowerPoint export pass in `ned3`. Existing local edits to both notebooks were preserved. Real acquisition-file validation and selection of color limits remain a user run with representative recordings; acquisition files are not present in this workspace.

Cell numbers below are zero-based JSON indices, not execution counts. Use cell IDs or headings to find cells after inserting new ones.

Run the focused checks with your `ned3` Python:

```text
python -m unittest discover -s spier16/Mistras/EasyAE/tests -v
```

The checks cover an explicit pooled PSD reference (even/odd window lengths, both boundary options, and multiple batch sizes), transient retention, short/silent signals, invalid input, synchronized image extents including one-column output, electrical bounds, distinct export names, all affected AE figures, and a six-slide synthetic PowerPoint export. A synthetic 10,000,000-sample run with max pooling, 4096-sample windows, 1080 columns, and batches of 16 took about 1.6 seconds in the local `ned3` environment. The full-band output was 16.88 MiB and peak Python/NumPy-traced allocation above the preallocated input was about 20.7 MiB. These are synthetic measurements, not a real-recording runtime guarantee or a measurement of total process/plotting RAM.

1. **Understand the behavior being replaced.**

   The old helper sets `step = max(1, n_samples // n_time_bins)`. When that step exceeds `nperseg`, analysis windows leave gaps, so a transient between windows can disappear. The replacement calculates overlapping window spectra first, then pools those spectra into display columns. Reducing the display-column count therefore does not skip interior analysis windows.

   Two integration differences need explicit handling:

   | Item | Existing helper | Replacement |
   | --- | --- | --- |
   | Return values | Frequencies, relative window centers, one power array, step, actual window length | Frequencies, time-bin edges, dictionary of linear power arrays keyed by mode |
   | Output time size | One center per power column | One more edge than power columns |
   | Time origin | Added by the caller | Applied inside the function through `time_offset` |
   | Pooling | None | Mean and/or per-frequency maximum |
   | Power storage | float32 | float64 accumulators and returned arrays |
   | Spectral units | One-sided PSD density | One-sided PSD density |

   Qualify “full signal”: with `boundary=None`, the new function uses all complete windows on its analysis grid, omits an incomplete tail, and applies a Hann taper at the selected boundaries. Set `boundary="zeros"` to include padded windows at the beginning and end. That option changes the boundary spectra; document the choice.

2. **Port the function and its imports.**

   In the combined notebook's import cell (index 1, ID `31f09141`), add:

   ```python
   import operator
   from numpy.lib.stride_tricks import sliding_window_view
   from scipy.signal import periodogram
   ```

   In “Define Spectrogram Utilities” (code index 44, ID `6f798326`), replace only the `spectrogram_strided_batched()` definition with the complete `compute_spectrogram()` definition from v4's index 21. Copy its validation, batching, windowing, pooling, scaling, and boundary behavior together. Avoid importing or executing the source notebook at runtime.

   Retain `welch_batched()`, `_as_float64_1d()`, `_double_onesided_power()`, and `as_strided`; the Welch implementation still depends on them. The removed helper's returned step and window-length variables are used only in the old calculation cell's diagnostics, so remove those assignments and messages there.

3. **Replace the AE calculation cell and expose the controls.**

   Update “Calculate AE Spectrogram” (code index 46, ID `2431d6a9`). Use the full-resolution `trimmed_ae_data[:, 1]` and `ae_sample_rate`. This preserves the accepted trigger/hammer alignment and manual trimming. Do not feed the downsampled overview into spectral analysis.

   Use the agreed 4096-sample window and retain the 1080-column target:

   ```python
   max_freq_ae_spec = 200e3
   nperseg_ae_spec = 4096
   ae_spectrogram_time_bins = 1080
   ae_spectrogram_mode = "max"       # "mean" for average linear PSD
   ae_spectrogram_batch_size = 16    # Tune for available RAM
   ae_spectrogram_boundary = None   # "zeros" includes padded boundaries

   ae_frequencies, ae_time_edges, ae_power_by_mode = compute_spectrogram(
       trimmed_ae_data[:, 1],
       ae_sample_rate,
       modes=(ae_spectrogram_mode,),
       nperseg=nperseg_ae_spec,
       noverlap=None,                # Half the actual window length
       n_time_bins=ae_spectrogram_time_bins,
       batch_size=ae_spectrogram_batch_size,
       window="hann",
       detrend="constant",
       boundary=ae_spectrogram_boundary,
       time_offset=float(trimmed_ae_data[0, 0]),
   )

   ae_freq_mask = ae_frequencies <= max_freq_ae_spec
   ae_masked_frequencies = ae_frequencies[ae_freq_mask]
   ae_masked_power = ae_power_by_mode[ae_spectrogram_mode][ae_freq_mask, :]
   np.maximum(ae_masked_power, np.finfo(ae_masked_power.dtype).tiny, out=ae_masked_power)
   np.log10(ae_masked_power, out=ae_masked_power)
   ae_masked_power *= 10
   ae_masked_Sxx_log = ae_masked_power
   # Release full-band linear output after retaining the displayed result.
   del ae_power_by_mode, ae_masked_power

   # Explicit centers, if needed for diagnostics or future numerical analysis.
   ae_sync_times = (ae_time_edges[:-1] + ae_time_edges[1:]) / 2
   ae_rel_times = ae_sync_times - float(trimmed_ae_data[0, 0])

   print(f"AE pooling: {ae_spectrogram_mode}")
   print(f"Selected samples: {len(trimmed_ae_data):,}")
   print(f"Displayed shape: {ae_masked_Sxx_log.shape}")
   print(f"Column duration: {np.diff(ae_time_edges)[0]:.6f} s")
   print(f"Plotted interval: {ae_time_edges[0]:.6f} to {ae_time_edges[-1]:.6f} s")
   ```

   Pool linear PSD before conversion to dB. Keep `ae_masked_Sxx_log` and `ae_masked_frequencies` as the plotting interface. The snippet deliberately avoids keeping a second full-band dB array; the downstream plots consume the masked array.

   `ae_time_edges` already includes the selected recording's start time. Do not add `trimmed_ae_data[0, 0]` again. Changing mode in this one-mode workflow requires rerunning the calculation cell. Optionally compute both modes in one call for comparison on a small selection, then select a mode for plotting; account for the additional memory.

4. **Update every AE image extent to use the returned edges.**

   Replace AE image x extents based on `ae_sync_times[0]` and `ae_sync_times[-1]` with `ae_time_edges[0]` and `ae_time_edges[-1]`. Keep centers available under their existing name for clarity, rather than assigning edges to a variable named `ae_sync_times`.

   | Cell index / ID | Required change |
   | --- | --- |
   | 55 / `2d7e73a2` | In `plot_dc_combined_preview()`, pass `ae_time_edges` for the AE tuple in the shared `imshow` loop. Leave the hydrophone tuple on its existing times. |
   | 57 / `dc-stacked-helper` | In `plot_dc_stacked_combined()`, use `ae_time_edges` in the AE branch. |
   | 64 / `ed14b472` | Update the AE-only spectrogram extent. |
   | 65 / `8f118892` | Update the AE extent and AE contribution to the optional full combined x limits. |
   | 66 / `864e40af` | Apply the same changes in the filtered-hydrophone comparison. |
   | 67 / `485261d7` | Update the AE signal/RMS/spectrogram figure extent. |

   Continue using `imshow` with the existing axes and layouts; the returned time edges are uniformly spaced. No need to copy v4's standalone `plot_spectrogram()` into this notebook, because the combined figures construct their own axes.

   Check `ae_masked_Sxx_log.shape[1] == len(ae_time_edges) - 1`, including the one-column case. Keep the electrical bounds based on retained acoustic recordings, as they are now. Missing AE image coverage must remain blank instead of stretching the image to the hydrophone or electrical interval. Keep the existing hydrophone timing behavior outside this migration.

   For initial transient inspection, consider `interpolation="nearest"` for AE images so interpolation does not blur individual columns. This affects display only and should be applied consistently to AE branches of the shared plotters.

5. **Identify the mode in figures and exports.**

   Add the active pooling mode to AE panel titles, such as `AE Spectrogram (max pooling)`. Label AE colorbars `PSD (dB re 1 V²/Hz)`. The old AE calculation already used density scaling, so this is a label clarification. Hydrophone code uses `scaling="spectrum"`; keep its labels and calculation separate when updating shared plotters.

   The existing AE color limits in index 51 (`-145` to `-110` dB) are starting values. Review them on a representative recording because max pooling usually raises displayed levels relative to mean pooling. A max column can contain peaks from different analysis windows at different frequencies; it is not one instantaneous spectrum, and changing the number of pooled windows changes its statistics.

   Extend `ae_spectrogram_suffix()` in index 25 (ID `d6fbd51c`) to include at least pooling mode, window length, display-column target, and boundary option. Use those controls only after they are defined. This distinguishes new exports from old strided images and distinguishes mean from max images. Preserve existing saved-path variables consumed by the optional PowerPoint export at index 71; regenerate the images before exporting the deck.

6. **Budget memory and runtime before a full recording.**

   At the former `nperseg=262144` and 1080 columns, each full-band float64 pooled array would be about **1.05 GiB**, before FFT workspace, dB conversion, or Matplotlib copies. Two modes require about **2.11 GiB** just for pooled output. This estimate assumes enough windows to populate all 1080 columns.

   Batch size limits working memory, not the size of the pooled result. Start with one mode and a batch size of 16. Mask before dB conversion, as in the snippet. The selected 4096-sample window reduces the same pooled output to about **16.9 MiB** per mode, and changes frequency resolution from `fs/262144` to `fs/4096`; choose that tradeoff deliberately. Window duration is `nperseg/fs`, and display-column duration is a separate quantity.

   The new calculation processes all analysis windows, so long runs can take longer than the old sparse-window method. First validate a short selection, then measure runtime and peak memory on a representative full selection. Lowering `n_time_bins` reduces output memory without introducing analysis gaps. If full-band allocation remains too large while the fine frequency resolution is required, treat early frequency filtering inside the helper as a separate, validated enhancement; masking after return cannot avoid that initial allocation.

7. **Validate the numerical behavior and the notebook integration.**

   Perform focused checks without requiring the interactive data-loading workflow:

   - Compare mean and max outputs against a small explicit reference: generate the same overlapping windows, call `periodogram()` with identical settings, assign windows by the returned column edges, and reduce linear PSD per column. Use a case where a display column spans multiple batches; confirm changing batch size does not change results.
   - Put a short tone burst in an interior gap that the old helper would skip (`old step > nperseg`). Confirm max pooling captures it in the expected frequency band and display interval. Confirm `max >= mean` elementwise when both modes use the same windows.
   - Confirm both modes produce identical frequencies and edges. Reducing `n_time_bins` must retain the same analysis-window grid, though pooling changes the displayed values.
   - Check silence gives finite dB values; a signal shorter than the requested window adapts correctly with `noverlap=None`; one output column plots successfully; and invalid input follows the source function's validation. Check an odd window length against the reference if it will be supported in user settings.
   - Check a nonzero, including negative, `time_offset` shifts edges exactly once. Place a burst at a known synchronized time and inspect its alignment with the waveform, hydrophone, DC voltage, and PD events.
   - Check start/end bursts with both boundary options. Document the incomplete-tail omission and boundary taper for `None`, and the padded boundary spectra for `"zeros"`.

   In the intended `ned3` kernel, restart and run the combined notebook in order with representative inputs. Inspect the 2x2 preview, AE/DC/PD stack, AE-only image, both hydrophone/AE comparisons, and AE comprehensive image. Exercise manual trimming, both overlap choices, and the optional full-extent view. Confirm unchanged RMS/electrical results and blank regions where acoustic data is missing. Regenerate saved images and exercise the optional PowerPoint export.

8. **Finish the migration.**

   Update the overview and spectrogram markdown to explain pooling, boundaries, units, rerun order, and memory controls. Remove the old helper and obsolete “strided” diagnostics. Search all code cells for `spectrogram_strided_batched`, `ae_spectrogram_step`, and `ae_spectrogram_nperseg`; expect no remaining code references. Review all remaining `ae_sync_times` uses to ensure image extents use edges. Clear stale outputs from changed cells, preserve notebook metadata/cell IDs and unrelated edits, and review the notebook diff before committing.

   The migration is complete when the transient-gap check passes, numerical results match the explicit pooled reference across batch sizes, every AE figure uses the correct synchronized edges and identifies its mode, a representative long selection fits memory, and saved figures/deck are regenerated successfully.
