"""Loading a run folder written by sptd_code/main.py."""
import collections
import json
import pickle
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# --------------------------------------------------------------------------- torch.save files without torch
_DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


class _StorageType:
    def __init__(self, name):
        self.dtype = _DTYPES[name]


def _rebuild_tensor_v2(storage, offset, size, stride, *_):
    if len(size) == 0:
        return storage[offset].copy()
    return np.lib.stride_tricks.as_strided(
        storage[offset:], shape=tuple(size), strides=[s * storage.itemsize for s in stride]
    ).copy()


def load_pt(path):
    """Read a tensor saved with torch.save, without importing torch.

    Uses a restricted unpickler that only allows the few torch globals a plain
    tensor needs, so it cannot run arbitrary code from the file.
    """
    z = zipfile.ZipFile(path)
    prefix = z.namelist()[0].split("/")[0]

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2
            if module == "torch" and name in _DTYPES:
                return _StorageType(name)
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")

        def persistent_load(self, pid):
            _, storage_type, key, _location, _numel = pid
            return np.frombuffer(z.read(f"{prefix}/data/{key}"), dtype=storage_type.dtype)

    return _Unpickler(z.open(f"{prefix}/data.pkl")).load()


# --------------------------------------------------------------------------- runs
@dataclass
class Run:
    """The predictions of one training run.

    preds_val[i, t] and preds_te[i, t] are the classes predicted for point i at checkpoint t;
    the last column is the final model. In runs from results version v3 on, validation and test
    are recorded at the same checkpoints (task 2.2). In the old seed-42 run, validation has one
    checkpoint per epoch and test eight, so validation indices are mapped to test by position.
    """
    path: Path
    dataset: str
    seed: int
    epochs: int
    schedule_interval: int  # the learning rate drops after every schedule_interval epochs
    preds_val: np.ndarray
    preds_te: np.ndarray
    true_val: np.ndarray
    true_te: np.ndarray
    softmax_te: Optional[np.ndarray] = None
    config: dict = field(default_factory=dict)

    @property
    def name(self):
        return f"{self.dataset} seed {self.seed}"

    @property
    def T_val(self):
        return self.preds_val.shape[1]

    @property
    def T_te(self):
        return self.preds_te.shape[1]

    @property
    def per_epoch(self):
        """Validation checkpoints per epoch (1 in the old seed-42 run, 8 for CIFAR, 11 for SVHN)."""
        return self.T_val // self.epochs

    @property
    def aligned(self):
        """True when validation and test share their checkpoints (results version v3 and later)."""
        return self.T_val == self.T_te

    def epoch_of(self, t):
        """Training epoch (0-based) during which validation checkpoint t was recorded."""
        return t // self.per_epoch

    def to_test(self, idx):
        """Test checkpoints matching validation checkpoints idx."""
        idx = sorted(int(i) for i in idx)
        return idx if self.aligned else map_indices(idx, self.T_val, self.T_te)


def map_indices(idx, T_source, T_target):
    """Map checkpoint indices between tensors by relative position in training."""
    out = []
    for i in idx:
        m = round(i / (T_source - 1) * (T_target - 1))
        if m not in out:
            out.append(m)
    return sorted(out)


def _from_folder_name(path):
    """Dataset and seed of a run without config.json (results from before task 2.1)."""
    match = re.match(r"(?P<dataset>[a-z0-9_]+?)_nntd_seed(?P<seed>\d+)", path.name)
    if match is None:
        raise ValueError(f"{path} has no config.json and its name doesn't say the dataset and seed")
    return match["dataset"], int(match["seed"])


def load_run(path, epochs=None, schedule_interval=25):
    """Load a run folder. config.json gives the settings; without it (old runs) they come from the
    folder name and the arguments."""
    path = Path(path)
    config = {}
    if (path / "config.json").exists():
        config = json.loads((path / "config.json").read_text())
        dataset, seed = config["dataset"], int(config["seed"])
        epochs = int(config["epochs"])
        schedule_interval = int(config["schedule_interval"])
    else:
        dataset, seed = _from_folder_name(path)
        if epochs is None:
            found = sorted(path.glob("preds_val_epoch*_run0.pt"),
                           key=lambda p: int(re.search(r"epoch(\d+)_", p.name)[1]))
            if not found:
                raise FileNotFoundError(f"no preds_val_epoch*_run0.pt in {path}")
            epochs = int(re.search(r"epoch(\d+)_", found[-1].name)[1])
    softmax = path / "softmax_te.pt"
    run = Run(
        path=path, dataset=dataset, seed=seed, epochs=epochs, schedule_interval=schedule_interval,
        preds_val=load_pt(path / f"preds_val_epoch{epochs}_run0.pt"),
        preds_te=load_pt(path / f"preds_te_epoch{epochs}_run0.pt"),
        true_val=load_pt(path / "true_val.pt"),
        true_te=load_pt(path / "true_te.pt"),
        softmax_te=load_pt(softmax) if softmax.exists() else None,
        config=config,
    )
    if run.T_val % epochs:
        raise ValueError(f"{path}: {run.T_val} validation checkpoints isn't a multiple of {epochs} epochs")
    return run


def find_runs(results_dir, include_legacy=False):
    """Run folders in results_dir: finished runs (with config.json) and, if asked, old runs without it."""
    runs = []
    for folder in sorted(Path(results_dir).iterdir()):
        if not folder.is_dir() or "_nntd_" not in folder.name:
            continue
        finished = (folder / "config.json").exists()
        legacy = not finished and include_legacy and any(folder.glob("preds_val_epoch*_run0.pt"))
        if finished or legacy:
            runs.append(folder)
    return runs
