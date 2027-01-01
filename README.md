# eeg-copilot

Clean an EEG recording in a few minutes, check every choice by eye, and keep a record that replays the result exactly.

eeg-copilot reads a recording and proposes bad channels, ICA components to remove and bad segments. Each proposal shows the number behind it. You accept or change each one in a local review screen, then export clean data, a report and a log. It runs on a laptop CPU and needs no account and no GPU. It works offline, unless you turn on the optional Second opinion, which sends a text summary to Claude.

![The review screen with a resting-state BioSemi recording from OpenNeuro ds002778. ICA removed the blinks. Hatched windows are bad segments.](docs/review.png)

## Why use it

Most EEG cleaning happens in one of two ways. A person scrolls through the data and clicks, which is slow and hard to repeat. Or a script runs with fixed thresholds, and nobody looks at the result. eeg-copilot puts the automatic proposals in front of the person, in the order the processing happens, and writes down what the person decided.

- **Proposals with reasons.** "T10: high-frequency noise above 50 Hz (robust z 6.6, limit 5)" tells you what to check. A bare list of channel names does not.
- **Fast review.** Click a channel name to mark it bad. Click a component card to keep or remove it. Drag across the traces to add a bad segment. Press C to compare before and after ICA.
- **Blinks are corrected, not cut.** ICA runs before the segment search, so the search sees the corrected data. A blink-heavy recording keeps its data.
- **Exact replay.** The log holds every decision and the SHA-256 of the input file, and the fitted ICA is saved beside it. `eeg-copilot run FILE --decisions LOG` rebuilds the output for a reviewer or a co-author. The replayed data matches the first export to floating-point rounding.
- **Standard outputs.** BrainVision data with BIDS derivative names, a `channels.tsv` with the status and the reason for each bad channel, a JSON sidecar, and an MNE HTML report.

## Install

Python 3.10 or later.

```bash
pip install git+https://github.com/Sophie-S-Z/eeg-copilot
```

The install is about 450 MB on Linux with Python 3.13, most of it SciPy, ONNX Runtime and the ICLabel model. In our test, a 10-minute, 64-channel recording at 512 Hz took 41 s from start to export and used 1.5 GB of memory.

## Use

Review one recording in your browser:

```bash
eeg-copilot review sub-01_task-rest_eeg.edf
```

The screen opens at `http://127.0.0.1:<port>/`. Work through the four steps on the left:

1. **Channels.** Check the proposed bad channels. Hover over a channel in the full list to see its numbers.
2. **Components.** Run ICA, then check the proposed artifact components. Each card shows the scalp map, the ICLabel class and its probability, the share of variance, and the spectrum from 1 to 45 Hz.
3. **Segments.** Check the windows that are still too large after ICA. Move the peak-to-peak limit or draw segments by hand.
4. **Export.** Set the filters, then export. "Open report" shows the result.

Clean without the review screen, for a batch or a pipeline:

```bash
eeg-copilot run sub-01_task-rest_eeg.edf                      # accept every proposal
eeg-copilot run sub-01_task-rest_eeg.edf --decisions sub-01_task-rest_desc-copilot_log.json
```

The second form replays a review into `replay/` beside the log. It stops if the input file is not the one in the log.

Outputs go to `derivatives/eeg-copilot/` at the root of the BIDS dataset that holds the file, or beside the file when it is not in one. Use `--out DIR` to change it. A file with BIDS names (`sub-*_task-*`) gets the `sub-*/ses-*/eeg/` folders, and the result passes the BIDS validator (3.1.1) with no errors.

| File | Contents |
| --- | --- |
| `*_desc-clean_eeg.vhdr`, `.vmrk`, `.eeg` | Clean data, average reference, with bad segments as `BAD_copilot` markers |
| `*_desc-clean_channels.tsv`, `.json` | Status of each channel, with the reason for each bad one |
| `*_desc-clean_eeg.json` | Sampling rate, reference and filters |
| `*_desc-copilot_log.json` | Every decision, the proposals, the file fingerprint and the software versions |
| `*_desc-copilot_ica.fif` | The fitted ICA, so a replay does not depend on the random seed or the platform |
| `*_desc-copilot_report.html` | Decisions, spectra before and after, and the removed components |
| `dataset_description.json`, `README.md`, `.bidsignore` | BIDS derivative description. The log, report and ICA are not BIDS file types, so `.bidsignore` lists them |

## What it does

The proposals use published methods with their default limits. All limits are in [`detect.py`](src/eegcopilot/detect.py) and [`pipeline.py`](src/eegcopilot/pipeline.py).

**Loading.** MNE-Python reads EDF, BDF, BrainVision, EEGLAB, FIF and the other formats it supports. Channels named EOG, ECG, EMG or similar get their correct type. When the file has no electrode positions, eeg-copilot matches the names to the standard 10-05 system. If at least 80% of the EEG channels match, the other "EEG" channels (for example BioSemi EXG inputs) become `misc` and do not take part in the cleaning.

**Bad channels**, on a 1 to 40 Hz copy, after the PREP pipeline (Bigdely-Shamlo et al., 2015):

- flat: robust amplitude below 0.1 µV or below 1% of the median channel;
- amplitude: robust z-score of log amplitude above 5, and at least 1.5 times the median channel;
- high-frequency noise: robust z-score of the 50 Hz-and-above power ratio above 5, with line-noise harmonics left out;
- correlation: in more than 1% of 1-second windows, no other channel correlates above 0.4. When more than half of the channels fail this test, the montage is too sparse for it, and it flags nothing.

**ICA.** Extended Infomax through Picard, on the good EEG channels, high-passed at 1 Hz, average reference, fixed seed. It uses up to 30 components, and fewer when the recording is short (about 20 samples per squared component). Windows above 500 µV are left out of the fit only. Long recordings are fitted on every k-th sample, with k chosen so the fit sees fewer than 90,000 samples. ICA allows this because it does not use sample order. ICLabel (Pion-Tonachini et al., 2019) labels each component. The proposal removes eye, muscle, heart, line-noise and channel-noise components at 80% probability or more. If the file has EOG channels, components that follow them are proposed too.

**Bad segments.** 1-second windows on the average-referenced data, after ICA when it ran, so the search sees the data the export writes. The limit is the global peak-to-peak threshold from Autoreject (Jas et al., 2017). BAD annotations that are already in the file stay.

**Export order.** Notch and band-pass filter, average reference, ICA, interpolation of the bad channels, average reference again. The default high-pass is 0.1 Hz, so ERP work keeps its slow components. The notch is on when line noise shows in the spectrum.

## Second opinion (optional)

The "Second opinion" button sends a text fingerprint of the recording and the current proposals to Claude, and shows its notes in each step. The fingerprint holds the file name, the channel names, the sampling rate, the per-channel numbers and the event counts. It holds no signal samples. Press "Fingerprint" to see the exact text.

```bash
pip install "eeg-copilot[planner] @ git+https://github.com/Sophie-S-Z/eeg-copilot"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

The review works the same without it. The model is Claude Opus 5.6, which needs an organization with 30-day data retention. Requests that the model declines go to a fallback model on the server.

## Limits

- The proposals suit scalp EEG with 16 or more channels. For a few bipolar channels (for example sleep EDF files), use the channel and segment steps and skip ICA.
- The whole recording stays in memory. Very long, dense recordings (several hours at high channel counts) need more memory than a laptop has.
- The validator gives one warning: `dataset_description.json` has no `Authors`. Add your names there before you share the dataset.
- One recording per review screen. Use `eeg-copilot run` for batches.

## Develop

```bash
git clone https://github.com/Sophie-S-Z/eeg-copilot && cd eeg-copilot
pip install -e ".[dev,planner]"
ruff check . && ruff format --check . && pytest
```

The browser test needs Playwright (`pip install playwright && playwright install chromium`). Without it, pytest skips that test.

The tests build a synthetic recording with a flat channel, a noisy channel and a movement artifact. They check the proposals, the server, the exports, and that a replay gives identical data.

## References

- Bigdely-Shamlo N, et al. The PREP pipeline: standardized preprocessing for large-scale EEG analysis. *Front Neuroinform*. 2015;9:16.
- Jas M, et al. Autoreject: automated artifact rejection for MEG and EEG data. *NeuroImage*. 2017;159:417-429.
- Pion-Tonachini L, et al. ICLabel: an automated electroencephalographic independent component classifier. *NeuroImage*. 2019;198:181-197.
- Ablin P, et al. Faster independent component analysis by preconditioning with Hessian approximations. *IEEE Trans Signal Process*. 2018;66(15):4040-4049.
- Gramfort A, et al. MEG and EEG data analysis with MNE-Python. *Front Neurosci*. 2013;7:267.

## License

The code is under the [PolyForm Noncommercial License 1.0.0](LICENSE). You may use, change and share it for research, teaching and other noncommercial purposes. Commercial use needs written permission from the author.
