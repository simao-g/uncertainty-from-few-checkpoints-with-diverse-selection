"""Loading a run: a folder written by sptd_code/main.py, or the compact file save_npz makes of it."""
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
    """Load a run folder, or a .npz file written by save_npz. In a folder, config.json gives the
    settings; without it (old runs) they come from the folder name and the arguments."""
    path = Path(path)
    if path.suffix == ".npz":
        return load_npz(path)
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
    """Runs in results_dir: .npz files written by save_npz, run folders of finished runs (with
    config.json) and, if asked, old run folders without it."""
    runs = []
    for folder in sorted(Path(results_dir).iterdir()):
        if folder.is_file() and folder.suffix == ".npz":
            runs.append(folder)
            continue
        if not folder.is_dir() or "_nntd_" not in folder.name:
            continue
        finished = (folder / "config.json").exists()
        legacy = not finished and include_legacy and any(folder.glob("preds_val_epoch*_run0.pt"))
        if finished or legacy:
            runs.append(folder)
    return runs


# --------------------------------------------------------------------------- compact files (task 8.3)
NPZ_FORMAT = 1


def public_config(config):
    """A run's settings without the paths of the machine that trained it, which name its user: each path
    setting (a key ending in _path) keeps only its last folder. No analysis reads them."""
    return {k: (Path(v).name + "/" if k.endswith("_path") and isinstance(v, str) and v.startswith("/") else v)
            for k, v in config.items()}
ARRAYS = ("preds_val", "preds_te", "true_val", "true_te", "softmax_te")


def save_npz(run, path):
    """Write a run to one compressed NumPy file: the arrays the analysis reads, and the settings.

    Class indices are stored in the smallest unsigned type that holds them (uint8 for every dataset
    here, which all have fewer than 256 classes), and load_npz casts them back to their original
    type: nothing is lost. The softmax outputs keep their type. The settings lose their paths (public_config).
    """
    arrays, dtypes = {}, {}
    for name in ARRAYS:
        a = getattr(run, name)
        if a is None:
            continue
        dtypes[name] = a.dtype.str
        if np.issubdtype(a.dtype, np.integer):
            if a.size and a.min() < 0:
                raise ValueError(f"{run.name}: {name} has negative values")
            a = a.astype(np.min_scalar_type(int(a.max()) if a.size else 0))
        arrays[name] = a
    meta = {"format": NPZ_FORMAT, "dataset": run.dataset, "seed": run.seed, "epochs": run.epochs,
            "schedule_interval": run.schedule_interval, "config": public_config(run.config),
            "source": Path(run.path).name, "dtypes": dtypes}
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


def load_npz(path):
    """Load a file written by save_npz: the same settings and arrays as load_run gives for the folder."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["meta"].item())
        if meta.get("format") != NPZ_FORMAT:
            raise ValueError(f"{path}: format {meta.get('format')}, expected {NPZ_FORMAT}")
        arrays = {name: np.ascontiguousarray(z[name].astype(meta["dtypes"][name]))
                  for name in ARRAYS if name in z.files}
    run = Run(path=path, dataset=meta["dataset"], seed=int(meta["seed"]), epochs=int(meta["epochs"]),
              schedule_interval=int(meta["schedule_interval"]), config=meta["config"],
              softmax_te=arrays.pop("softmax_te", None), **arrays)
    if run.T_val % run.epochs:
        raise ValueError(f"{path}: {run.T_val} validation checkpoints isn't a multiple of {run.epochs} epochs")
    return run


def run_differences(a, b):
    """What differs between two runs: settings (paths aside, see public_config), or arrays not identical
    bit for bit (empty if none)."""
    diffs = [f for f in ("dataset", "seed", "epochs", "schedule_interval") if getattr(a, f) != getattr(b, f)]
    if public_config(a.config) != public_config(b.config):
        diffs.append("config")
    for name in ARRAYS:
        x, y = getattr(a, name), getattr(b, name)
        if x is None or y is None:
            if (x is None) != (y is None):
                diffs.append(name)
        elif x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
            diffs.append(name)
    return diffs
