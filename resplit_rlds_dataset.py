#!/usr/bin/env python
"""
resplit_rlds_dataset.py

Read an existing RLDS/TFDS dataset (such as one produced by
``3_convert_data_to_rlds.py`` or ``combine_rlds_datasets.py``) and rewrite it
as a new RLDS/TFDS dataset with a fresh train/val split.

How it works:
    Rather than manually shuffling tfrecord shards and patching metadata (which
    is brittle), this regenerates a fresh dataset. All episodes from ALL splits
    of the source dataset are pooled together, shuffled deterministically
    (--seed), and then divided into ``train`` and ``val`` splits according to
    --train-ratio. The feature schema is copied verbatim from the source, so
    image encoding, tensor shapes, and docs are preserved.

Input:
    The source dataset path, which may point either at:
        - the dataset directory (e.g. ``vla_data/rlds/openteach_franka``), in
          which case the single version subdirectory is auto-detected, or
        - the versioned directory directly
          (e.g. ``vla_data/rlds/openteach_franka/1.0.0``).

Output:
    A TFDS dataset (RLDS layout) written under ``--output-dir`` with
    ``--dataset-name``
    (default: ``<source_name>_train_val_split_<train%>_val_<val%>``,
    e.g. ``openteach_franka_train_val_split_90_val_10``), containing the same
    episodes distributed across ``train`` and ``val`` splits.

    The splits are recorded by name in the TFDS metadata, which is exactly how
    OpenVLA's fine-tuning pipeline selects data: it checks
    ``builder.info.splits`` and loads the split named ``train`` for training
    and ``val`` for validation (openvla falls back to slicing
    ``train[:95%]``/``train[95%:]`` only when no ``val`` split exists;
    openvla-oft requires the named splits). Both splits are guaranteed
    non-empty here.

Example:
    python resplit_rlds_dataset.py \
        vla_data/rlds/openteach_franka \
        --train-ratio 0.9 \
        --output-dir vla_data/rlds

Notes:
    - Run this with an environment that has tensorflow + tensorflow_datasets
      installed (e.g. the OpenVLA env).
"""

import argparse
import os
import random
import shutil
from pathlib import Path

# Reduce TF log spam and keep the (GPU-less) build off any CUDA device.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


# Configuration populated by ``main`` and read by the TFDS builder (TFDS
# instantiates builders without arguments, so runtime options are passed here).
CONFIG = {
    "builder_dir": None,     # Versioned source builder dir.
    # Per-split list of (source_split, index_within_split) episode handles.
    "split_episodes": {"train": [], "val": []},
}


def _resolve_builder_dir(path: str) -> str:
    """Resolve a user-supplied source path to a TFDS versioned builder dir.

    Accepts either the dataset directory (with a single version subdir) or the
    versioned directory directly. Returns the absolute versioned dir path.
    """
    abs_path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(abs_path):
        raise FileNotFoundError(f"Source path does not exist or is not a directory: {abs_path}")

    # A versioned builder dir contains the TFDS metadata files directly.
    if os.path.isfile(os.path.join(abs_path, "dataset_info.json")):
        return abs_path

    # Otherwise treat it as a dataset dir and look for version subdirectories
    # (directories that themselves contain dataset_info.json).
    version_dirs = sorted(
        entry.path
        for entry in os.scandir(abs_path)
        if entry.is_dir()
        and os.path.isfile(os.path.join(entry.path, "dataset_info.json"))
    )
    if not version_dirs:
        raise FileNotFoundError(
            f"No TFDS dataset found at {abs_path}. Expected either a "
            "dataset_info.json here or a version subdirectory containing one."
        )
    if len(version_dirs) > 1:
        raise ValueError(
            f"Multiple version subdirectories found under {abs_path}: "
            f"{version_dirs}. Point directly at the versioned directory you want."
        )
    return version_dirs[0]


def _to_numpy(value):
    """Recursively convert a loaded TFDS episode structure to plain python.

    - Nested dicts are converted key-by-key.
    - The ``steps`` sub-``Dataset`` (a ``tf.data.Dataset``) is materialized into
      a list of step dicts.
    - ``Text`` tensors (scalar strings) are decoded to python ``str``.
    - Everything else becomes a numpy array/scalar.
    """
    import tensorflow as tf

    if isinstance(value, dict):
        return {k: _to_numpy(v) for k, v in value.items()}

    if isinstance(value, tf.data.Dataset):
        return [_to_numpy(element) for element in value]

    if isinstance(value, tf.Tensor):
        np_value = value.numpy()
        # Decode scalar byte strings (Text feature) to utf-8 python strings.
        if isinstance(np_value, bytes):
            return np_value.decode("utf-8")
        return np_value

    return value


def _make_builder_class():
    """Create the TFDS builder class (imported lazily so --help stays fast)."""
    import tensorflow_datasets as tfds

    class ResplitRlds(tfds.core.GeneratorBasedBuilder):
        """An RLDS dataset rewritten with a new train/val split."""

        VERSION = tfds.core.Version("1.0.0")
        RELEASE_NOTES = {"1.0.0": "Initial release."}

        def _info(self) -> "tfds.core.DatasetInfo":
            # Reuse the feature spec from the source verbatim.
            source_builder = tfds.builder_from_directory(CONFIG["builder_dir"])
            return tfds.core.DatasetInfo(
                builder=self,
                description=(
                    "RLDS dataset re-split into train/val for OpenVLA "
                    "fine-tuning."
                ),
                features=source_builder.info.features,
            )

        def _split_generators(self, dl_manager):
            return {
                out_split: self._generate_examples(out_split)
                for out_split, episodes in CONFIG["split_episodes"].items()
                if episodes
            }

        def _generate_examples(self, out_split):
            source_builder = tfds.builder_from_directory(CONFIG["builder_dir"])
            wanted = CONFIG["split_episodes"][out_split]
            # Group wanted indices by source split so each split is read once.
            by_split = {}
            for src_split, idx in wanted:
                by_split.setdefault(src_split, set()).add(idx)
            for src_split, indices in by_split.items():
                ds = source_builder.as_dataset(split=src_split)
                for local_idx, episode in enumerate(ds):
                    if local_idx not in indices:
                        continue
                    example = _to_numpy(episode)
                    key = f"{src_split}__{local_idx:06d}"
                    yield key, example

    return ResplitRlds


def _default_output_dir() -> str:
    return str(Path(__file__).resolve().parent / "vla_data" / "rlds")


def _default_source_path() -> str:
    return str(Path(__file__).resolve().parent / "vla_data" / "rlds" )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rewrite an RLDS dataset with a new train/val split."
    )
    parser.add_argument(
        "source_path",
        nargs="?",
        default=_default_source_path(),
        help="Source RLDS dataset path. May be a dataset directory (version "
        "auto-detected) or a versioned directory directly "
        "(default: vla_data/rlds).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.9,
        help="Fraction of episodes assigned to the train split; the rest go "
        "to val (default: 0.9).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for the episode shuffle before splitting (default: 0).",
    )
    parser.add_argument(
        "--output-dir",
        default=_default_output_dir(),
        help="TFDS data directory to write the re-split dataset into "
        "(default: vla_data/rlds).",
    )
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="TFDS dataset name for the output (must match [a-z0-9_]+). "
        "Default: '<source_name>_train_val_split_<train%%>_val_<val%%>', e.g. "
        "'openteach_franka_train_val_split_90_val_10'.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete any existing dataset of the same name/version first.",
    )
    args = parser.parse_args()

    if not 0.0 < args.train_ratio < 1.0:
        parser.error("--train-ratio must be strictly between 0 and 1.")

    import tensorflow_datasets as tfds

    try:
        builder_dir = _resolve_builder_dir(args.source_path)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    source_builder = tfds.builder_from_directory(builder_dir)
    source_name = os.path.basename(os.path.dirname(builder_dir)) or source_builder.name

    # Encode the split ratio into the default name,
    # e.g. 0.9 -> <source>_train_val_split_90_val_10
    # (non-integer percentages use 'p' for the decimal point, e.g. 92p5).
    train_pct = f"{args.train_ratio * 100:g}".replace(".", "p")
    val_pct = f"{(1.0 - args.train_ratio) * 100:g}".replace(".", "p")
    dataset_name = args.dataset_name or (
        f"{source_name}_train_val_split_{train_pct}_val_{val_pct}"
    )
    if not dataset_name.replace("_", "").isalnum() or not dataset_name.islower():
        parser.error(
            "--dataset-name must contain only lowercase letters, digits, and underscores."
        )

    output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    existing = os.path.join(output_dir, dataset_name)
    if os.path.realpath(existing) == os.path.realpath(os.path.dirname(builder_dir)):
        parser.error(
            f"Output dataset would overwrite the source dataset ({existing}). "
            "Pick a different --dataset-name or --output-dir."
        )

    # Pool every episode from every source split, then shuffle and divide.
    episodes = []  # (source_split, index_within_split)
    for split, split_info in source_builder.info.splits.items():
        episodes.extend((split, idx) for idx in range(split_info.num_examples))
    total = len(episodes)
    if total < 2:
        parser.error(f"Source dataset only has {total} episode(s); cannot split.")

    rng = random.Random(args.seed)
    rng.shuffle(episodes)
    num_train = int(round(total * args.train_ratio))
    num_train = min(max(num_train, 1), total - 1)  # both splits non-empty

    CONFIG["builder_dir"] = builder_dir
    CONFIG["split_episodes"] = {
        "train": episodes[:num_train],
        "val": episodes[num_train:],
    }

    print(f"Source: {source_name}  [{builder_dir}]")
    print(f"  source splits : {', '.join(f'{s}={i.num_examples}' for s, i in source_builder.info.splits.items())}")
    print(f"  total episodes: {total}")
    print(f"  new split     : train={num_train}, val={total - num_train} "
          f"(ratio {args.train_ratio}, seed {args.seed})")

    builder_cls = _make_builder_class()
    # Override the TFDS-derived name with the user-provided one.
    builder_cls.name = dataset_name

    out_builder = builder_cls(data_dir=output_dir)

    if args.overwrite:
        if os.path.isdir(existing):
            print(f"Removing existing dataset at {existing}")
            shutil.rmtree(existing)
    elif os.path.isdir(existing):
        # TFDS's download_and_prepare() is a silent no-op when a prepared
        # dataset of the same name/version already exists. Fail loudly so the
        # user knows nothing was regenerated.
        parser.error(
            f"A prepared dataset already exists at {existing}.\n"
            "TFDS will NOT regenerate it, so your current --train-ratio/--seed "
            "would be ignored and the old data reused.\n"
            "Re-run with --overwrite to delete it and rebuild."
        )

    print(f"\nBuilding re-split RLDS dataset '{dataset_name}' -> {output_dir} ...")
    out_builder.download_and_prepare()
    print("\nDone.")
    print(f"Dataset written to: {os.path.join(output_dir, dataset_name)}")


if __name__ == "__main__":
    main()
