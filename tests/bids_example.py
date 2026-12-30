"""Write a small BIDS-named recording, for the BIDS validator check in CI.

Usage: python tests/bids_example.py OUT_DIR
"""

import sys
from pathlib import Path

import mne
import numpy as np

root = Path(sys.argv[1])
folder = root / "sub-01" / "eeg"
folder.mkdir(parents=True, exist_ok=True)
(root / "dataset_description.json").write_text('{"Name": "example", "BIDSVersion": "1.10.0"}')
names = "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2".split()
rng = np.random.default_rng(0)
n = 60 * 250
sources = np.vstack([np.sin(2 * np.pi * f * np.arange(n) / 250) for f in (6, 10, 13, 20)])
x = rng.standard_normal((len(names), 4)) @ sources * 10e-6 + rng.standard_normal((len(names), n)) * 2e-6
raw = mne.io.RawArray(x, mne.create_info(names, 250.0, "eeg"), verbose="error")
raw.save(folder / "sub-01_task-rest_eeg.fif", overwrite=True, verbose="error")
