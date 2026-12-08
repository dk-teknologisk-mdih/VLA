"""Check that normalization + timing/chunking at inference match training.

Verifies, for a fine-tuned OpenVLA / OpenVLA-OFT checkpoint:

  1. STATS FILE   - `dataset_statistics.json` exists in the checkpoint, contains
                    the expected --unnorm-key, and has sane action/proprio stats
                    (dims, q01/q99 fields, gripper mask).
  2. CONSTANTS    - the constants openvla-oft would select AT INFERENCE TIME
                    (chosen by substring-matching sys.argv in
                    openvla-oft/prismatic/vla/constants.py!) match what was used
                    during training (LIBERO: BOUNDS_Q99, chunk=8, proprio_dim=8).
  3. DATASET      - stats recomputed from the RLDS dataset match the stats saved
                    in the checkpoint (i.e. the checkpoint was trained on this
                    dataset and the JSON was not stale/copied from elsewhere).
  4. ROUND-TRIP   - normalizing raw dataset actions with the exact training
                    formula and un-normalizing with the exact inference formula
                    recovers the original values; the gripper dim passes through
                    unnormalized; inference proprio normalization matches
                    training proprio normalization.
  5. TIMING       - the effective per-action execution time of
                    5_control_robot_using_VLA.py (steps-per-action / deoxys Hz)
                    matches the training dataset timestep (1 / target-hz from
                    3_convert_data_to_rlds.py), and reports chunk-consumption
                    numbers.

Example:
    python check_train_inference_consistency.py \
        --checkpoint runs/finetune/oft/openvla-7b+red_block_in_cardboard_v3_train_val_split_90_val_10+b32+lr-0.0005+lora-r32+dropout-0.0--image_aug--slurm-7261 \
        --unnorm-key red_block_in_cardboard_v3_train_val_split_90_val_10

Exits non-zero if any check FAILs.
"""

import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Training-side constants used by this repo's pipeline (see plan/report):
#   - 3_convert_data_to_rlds.py --target-hz default
#   - deoxys FrankaInterface default control_freq (config/charmander.yml POLICY_RATE)
DEFAULT_TARGET_HZ = 5.0
DEFAULT_DEOXYS_HZ = 20.0

_RESULTS = []  # (level, section, message)


def report(level, section, message):
    _RESULTS.append((level, section, message))
    print(f"[{level:4s}] {section}: {message}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Checkpoint directory containing dataset_statistics.json.")
    parser.add_argument("--unnorm-key", type=str, default=None,
                        help="Un-normalization key used at inference (--unnorm-key of "
                        "5_control_robot_using_VLA.py). Default: the sole key in the "
                        "checkpoint's dataset_statistics.json.")
    parser.add_argument("--rlds-data-dir", type=str, default="vla_data/rlds",
                        help="Root directory of RLDS datasets. Default: vla_data/rlds.")
    parser.add_argument("--dataset-name", type=str, default=None,
                        help="RLDS dataset name to recompute stats from. "
                        "Default: same as --unnorm-key.")
    parser.add_argument("--split", type=str, default="train",
                        help="Dataset split used for training stats. Default: train.")
    parser.add_argument("--skip-dataset", action="store_true",
                        help="Skip recomputing statistics from the RLDS dataset "
                        "(sections 3 and the dataset-based round-trip use saved stats only).")
    parser.add_argument("--inference-argv", type=str, default=None,
                        help="The exact command line you use to launch inference "
                        "(quoted string). Used to simulate openvla-oft's sys.argv-based "
                        "constant selection. Default: constructed from --checkpoint/--unnorm-key.")
    parser.add_argument("--target-hz", type=float, default=DEFAULT_TARGET_HZ,
                        help="RLDS conversion frequency used in 3_convert_data_to_rlds.py "
                        f"(default: {DEFAULT_TARGET_HZ}).")
    parser.add_argument("--deoxys-hz", type=float, default=DEFAULT_DEOXYS_HZ,
                        help=f"deoxys control/policy rate (default: {DEFAULT_DEOXYS_HZ}, "
                        "see config/charmander.yml POLICY_RATE).")
    parser.add_argument("--steps-per-action", type=int, default=4,
                        help="--steps-per-action you pass to 5_control_robot_using_VLA.py "
                        "(default: 4).")
    parser.add_argument("--num-roundtrip-samples", type=int, default=5000,
                        help="Max transitions sampled for the round-trip test. Default: 5000.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# 1. Checkpoint stats file
# ---------------------------------------------------------------------------
def check_stats_file(args):
    stats_path = os.path.join(args.checkpoint, "dataset_statistics.json")
    if not os.path.isfile(stats_path):
        report("FAIL", "stats-file",
               f"'{stats_path}' not found. Without it, inference silently falls back to "
               "the stats baked into the base model (e.g. bridge_orig) -> wrong actions!")
        return None, None
    with open(stats_path) as f:
        all_stats = json.load(f)
    keys = list(all_stats.keys())
    report("INFO", "stats-file", f"found '{stats_path}' with keys: {keys}")

    if args.unnorm_key is None:
        if len(keys) == 1:
            args.unnorm_key = keys[0]
            report("INFO", "stats-file", f"--unnorm-key not given; using sole key '{args.unnorm_key}'")
        else:
            report("FAIL", "stats-file",
                   f"multiple keys {keys} in stats file; pass --unnorm-key explicitly.")
            return None, all_stats
    if args.unnorm_key not in all_stats:
        report("FAIL", "stats-file",
               f"--unnorm-key '{args.unnorm_key}' not in stats file keys {keys}. "
               "Inference would abort (or worse, use wrong stats).")
        return None, all_stats
    report("PASS", "stats-file", f"--unnorm-key '{args.unnorm_key}' matches the stats file.")

    stats = all_stats[args.unnorm_key]
    action = stats.get("action", {})
    proprio = stats.get("proprio", {})
    for field in ("q01", "q99", "min", "max"):
        if field not in action:
            report("FAIL", "stats-file", f"action stats missing '{field}' (needed for BOUNDS_Q99).")
    action_dim = len(action.get("q01", []))
    proprio_dim = len(proprio.get("q01", [])) if proprio else 0
    report("INFO", "stats-file",
           f"action_dim={action_dim}, proprio_dim={proprio_dim}, "
           f"num_transitions={stats.get('num_transitions')}, "
           f"num_trajectories={stats.get('num_trajectories')}")

    mask = action.get("mask")
    if mask is None:
        report("WARN", "stats-file", "action stats have no 'mask'; all dims will be (un)normalized.")
    elif mask[:6] == [True] * 6 and mask[6] is False:
        report("PASS", "stats-file",
               "action mask = [T]*6 + [F]: gripper dim passes through unnormalized "
               "(raw {0,1}), consistent with training.")
    else:
        report("WARN", "stats-file", f"unexpected action mask {mask}; verify intent.")

    if proprio and any(v != 0.0 for v in proprio.get("q99", [])):
        report("PASS", "stats-file", "proprio stats are non-zero (OFT-style checkpoint).")
    else:
        report("WARN", "stats-file",
               "proprio stats are all zeros (base-OpenVLA-style checkpoint); "
               "do NOT use --use-proprio with this checkpoint.")
    return stats, all_stats


# ---------------------------------------------------------------------------
# 2. openvla-oft constants as selected at inference time
# ---------------------------------------------------------------------------
def load_oft_constants_with_argv(simulated_argv):
    """Load openvla-oft's constants.py in isolation with a simulated sys.argv.

    The module chooses LIBERO/ALOHA/BRIDGE constants by substring-matching
    sys.argv at import time, so we must replicate the inference argv exactly.
    """
    path = os.path.join(SCRIPT_DIR, "openvla-oft", "prismatic", "vla", "constants.py")
    old_argv = sys.argv
    sys.argv = simulated_argv
    try:
        spec = importlib.util.spec_from_file_location("_oft_constants_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = old_argv
    return mod


def check_constants(args, stats):
    argv_str = args.inference_argv or (
        f"5_control_robot_using_VLA.py --model {args.checkpoint} "
        f"--unnorm-key {args.unnorm_key} --use-oft"
    )
    report("INFO", "constants", f"simulating inference argv: {argv_str}")
    for kw in ("aloha", "bridge", "libero"):
        if kw in argv_str.lower():
            report("WARN", "constants",
                   f"inference command contains '{kw}' -> openvla-oft will select "
                   f"{kw.upper()} constants at import time! Make sure training used the same.")
    mod = load_oft_constants_with_argv(argv_str.split())

    # Training in this repo used the LIBERO fallback (dataset names contain no
    # platform keyword): BOUNDS_Q99, chunk=8, action_dim=7, proprio_dim=8.
    expected = {"NUM_ACTIONS_CHUNK": 8, "ACTION_DIM": 7, "PROPRIO_DIM": 8,
                "ACTION_PROPRIO_NORMALIZATION_TYPE": "bounds_q99"}
    actual = {
        "NUM_ACTIONS_CHUNK": mod.NUM_ACTIONS_CHUNK,
        "ACTION_DIM": mod.ACTION_DIM,
        "PROPRIO_DIM": mod.PROPRIO_DIM,
        "ACTION_PROPRIO_NORMALIZATION_TYPE": str(mod.ACTION_PROPRIO_NORMALIZATION_TYPE.value),
    }
    ok = True
    for k, v in expected.items():
        if actual[k] != v:
            ok = False
            report("FAIL", "constants",
                   f"{k} = {actual[k]} at inference, but training (LIBERO fallback) used {v}.")
    if ok:
        report("PASS", "constants",
               f"inference selects platform '{mod.ROBOT_PLATFORM}' -> {actual} "
               "(matches training-time LIBERO fallback).")

    if stats is not None:
        adim = len(stats["action"]["q01"])
        pdim = len(stats.get("proprio", {}).get("q01", []))
        if adim != mod.ACTION_DIM:
            report("FAIL", "constants",
                   f"checkpoint action stats dim {adim} != inference ACTION_DIM {mod.ACTION_DIM}.")
        if pdim and pdim != mod.PROPRIO_DIM:
            report("FAIL", "constants",
                   f"checkpoint proprio stats dim {pdim} != inference PROPRIO_DIM {mod.PROPRIO_DIM}.")
    return mod


# ---------------------------------------------------------------------------
# 3. Recompute dataset statistics from RLDS and compare
# ---------------------------------------------------------------------------
def load_rlds_arrays(args, expected_transitions=None):
    """Return (actions, states, split_label) from the RLDS dataset.

    Training statistics are computed over the *whole* dataset (all splits), so if
    the requested split's transition count does not match `expected_transitions`,
    all splits combined are tried as well.
    """
    name = args.dataset_name or args.unnorm_key
    ds_root = os.path.join(args.rlds_data_dir, name)
    version_dirs = sorted(glob.glob(os.path.join(ds_root, "*", "dataset_info.json")))
    if not version_dirs:
        report("WARN", "dataset", f"no RLDS dataset found under '{ds_root}'; skipping.")
        return None, None, None
    version_dir = os.path.dirname(version_dirs[-1])

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    import tensorflow_datasets as tfds

    builder = tfds.builder_from_directory(version_dir)
    splits = list(builder.info.splits.keys())
    report("INFO", "dataset", f"reading '{version_dir}' (splits: {splits})...")

    def read_split(split):
        actions, states = [], []
        for ep in builder.as_dataset(split=split):
            for st in tfds.as_numpy(ep["steps"]):
                actions.append(st["action"])
                obs = st["observation"]
                key = "state" if "state" in obs else ("proprio" if "proprio" in obs else None)
                if key is not None:
                    states.append(obs[key])
        return (np.asarray(actions, dtype=np.float64),
                np.asarray(states, dtype=np.float64) if states else None)

    per_split = {s: read_split(s) for s in splits}
    all_actions = np.concatenate([per_split[s][0] for s in splits])
    all_states = (np.concatenate([per_split[s][1] for s in splits])
                  if all(per_split[s][1] is not None for s in splits) else None)

    choices = {**{s: per_split[s] for s in splits}, "all splits combined": (all_actions, all_states)}
    label = args.split if args.split in choices else "all splits combined"
    if expected_transitions is not None:
        matching = [lb for lb, (a, _) in choices.items() if len(a) == expected_transitions]
        if matching:
            label = matching[0]
            report("INFO", "dataset",
                   f"saved num_transitions={expected_transitions} matches '{label}' "
                   f"-> training statistics were computed over '{label}'.")
        else:
            report("WARN", "dataset",
                   f"saved num_transitions={expected_transitions} matches no split "
                   f"({ {lb: len(a) for lb, (a, _) in choices.items()} }); the checkpoint "
                   "stats may come from a different dataset version!")
    actions, states = choices[label]
    report("INFO", "dataset",
           f"using '{label}': {len(actions)} transitions"
           + (f", state dim {states.shape[1]}" if states is not None else ", no state key"))
    return actions, states, label


def compute_stats(x):
    return {
        "mean": x.mean(0), "std": x.std(0), "min": x.min(0), "max": x.max(0),
        "q01": np.quantile(x, 0.01, axis=0), "q99": np.quantile(x, 0.99, axis=0),
    }


def compare_stats(saved, computed, what):
    worst = 0.0
    for field in ("min", "max", "q01", "q99", "mean", "std"):
        if field not in saved:
            continue
        a = np.asarray(saved[field], dtype=np.float64)
        b = computed[field]
        if a.shape != b.shape:
            report("FAIL", "dataset", f"{what}.{field}: shape {a.shape} vs recomputed {b.shape}.")
            return
        diff = float(np.max(np.abs(a - b)))
        worst = max(worst, diff)
        if diff > 1e-3:
            report("FAIL", "dataset",
                   f"{what}.{field}: max |saved - recomputed| = {diff:.6f} (> 1e-3). "
                   "Checkpoint stats do NOT match this dataset/split!")
        elif diff > 1e-5:
            report("WARN", "dataset", f"{what}.{field}: max diff {diff:.2e} (small; "
                   "likely float32-vs-float64 or quantile interpolation).")
    if worst <= 1e-3:
        report("PASS", "dataset", f"{what} stats match the recomputed dataset stats "
               f"(worst field diff {worst:.2e}).")


# ---------------------------------------------------------------------------
# 4. Round-trip: training normalize -> inference un-normalize
# ---------------------------------------------------------------------------
def train_normalize(x, stats):
    """Exact replica of openvla-oft normalize_action_and_proprio (BOUNDS_Q99)."""
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool)
    norm = np.clip(2 * (x - low) / (high - low + 1e-8) - 1, -1, 1)
    out = np.where(mask, norm, x)
    zeros_mask = np.asarray(stats["min"]) == np.asarray(stats["max"])
    return np.where(zeros_mask, 0.0, out)


def inference_unnormalize_oft(norm, stats):
    """Exact replica of OFT modeling_prismatic._unnormalize_actions (BOUNDS_Q99)."""
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool)
    return np.where(mask, 0.5 * (norm + 1) * (high - low + 1e-8) + low, norm)


def inference_unnormalize_base(norm, stats):
    """Exact replica of base openvla predict_action un-normalization (no +1e-8)."""
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool)
    return np.where(mask, 0.5 * (norm + 1) * (high - low) + low, norm)


def inference_normalize_proprio(x, stats):
    """Inference proprio normalization: the REAL openvla-oft normalize_proprio
    (run in a subprocess, since importing openvla-oft utils alongside
    tensorflow can crash in this environment), else a replica of it
    (incl. the zeros_mask fix applied to this repo's copy of openvla-oft).
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    real = _run_real_normalize_proprio(x, stats)
    if real is not None:
        return real
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool)
    out = np.clip(np.where(mask, 2 * (x - low) / (high - low + 1e-8) - 1, x), -1.0, 1.0)
    zeros_mask = np.asarray(stats["min"]) == np.asarray(stats["max"])
    return np.where(zeros_mask, 0.0, out)


_REAL_PROPRIO_SUBPROCESS_SRC = r"""
import json, sys, types, importlib.util
import numpy as np
sys.path.insert(0, sys.argv[1])
if importlib.util.find_spec("json_numpy") is None:
    stub = types.ModuleType("json_numpy"); stub.patch = lambda: None
    sys.modules["json_numpy"] = stub
from experiments.robot.openvla_utils import normalize_proprio
payload = json.load(open(sys.argv[2]))
x = np.asarray(payload["x"])
out = np.stack([normalize_proprio(row, payload["stats"]) for row in x])
print(json.dumps(out.tolist()))
"""


def _run_real_normalize_proprio(x, stats):
    """Evaluate the actual openvla-oft normalize_proprio in a subprocess."""
    import subprocess
    import tempfile

    stats_json = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in stats.items()}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"x": x.tolist(), "stats": stats_json}, f)
        payload_path = f.name
    try:
        # Hide CUDA and quiet TF: importing openvla-oft utils pulls in torch and
        # tensorflow together, which can segfault on CUDA init in this env.
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TF_CPP_MIN_LOG_LEVEL="3",
                   TF_ENABLE_ONEDNN_OPTS="0")
        proc = subprocess.run(
            [sys.executable, "-c", _REAL_PROPRIO_SUBPROCESS_SRC,
             os.path.join(SCRIPT_DIR, "openvla-oft"), payload_path],
            capture_output=True, text=True, timeout=300, env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"subprocess exited {proc.returncode}: {proc.stderr[-200:]}")
        result = np.asarray(json.loads(proc.stdout.splitlines()[-1]), dtype=np.float64)
        report("INFO", "round-trip", "tested the REAL openvla-oft normalize_proprio() (subprocess).")
        return result
    except Exception as e:
        report("WARN", "round-trip",
               f"could not run the real openvla-oft normalize_proprio ({e}); using a replica.")
        return None
    finally:
        os.unlink(payload_path)


def check_roundtrip(args, stats, actions, states):
    a_stats = stats["action"]
    if actions is None:
        # Fall back to synthetic samples spanning the saved stats range.
        rng = np.random.default_rng(0)
        low = np.asarray(a_stats["min"], dtype=np.float64)
        high = np.asarray(a_stats["max"], dtype=np.float64)
        actions = rng.uniform(low, high, size=(args.num_roundtrip_samples, len(low)))
        report("INFO", "round-trip", "no dataset available; using synthetic action samples.")
    if len(actions) > args.num_roundtrip_samples:
        idx = np.random.default_rng(0).choice(len(actions), args.num_roundtrip_samples, replace=False)
        actions = actions[idx]

    low = np.asarray(a_stats["q01"], dtype=np.float64)
    high = np.asarray(a_stats["q99"], dtype=np.float64)
    mask = np.asarray(a_stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool)
    zeros_mask = np.asarray(a_stats["min"]) == np.asarray(a_stats["max"])

    norm = train_normalize(actions, a_stats)
    clipped_frac = np.mean(((actions < low) | (actions > high)) & mask & ~zeros_mask, axis=0)
    report("INFO", "round-trip",
           f"fraction of actions outside [q01,q99] (clipped in training) per dim: "
           f"{np.array2string(clipped_frac, precision=3)}")

    in_range = (actions >= low) & (actions <= high) & mask & ~zeros_mask
    for label, unnorm_fn in (("OFT", inference_unnormalize_oft),
                             ("base-openvla", inference_unnormalize_base)):
        recovered = unnorm_fn(norm, a_stats)
        err = np.abs(recovered - actions)[in_range]
        max_err = float(err.max()) if err.size else 0.0
        if max_err < 1e-6:
            report("PASS", "round-trip",
                   f"[{label} formula] train-normalize -> inference-un-normalize recovers "
                   f"actions exactly (max err {max_err:.2e} on unclipped entries).")
        else:
            report("FAIL", "round-trip",
                   f"[{label} formula] round-trip max error {max_err:.2e} on unclipped entries.")

    # Gripper (masked dim) must pass through untouched in BOTH directions.
    gdim = int(np.where(~mask)[0][0]) if (~mask).any() else None
    if gdim is not None:
        if np.array_equal(norm[:, gdim], actions[:, gdim]) and \
           np.array_equal(inference_unnormalize_oft(norm, a_stats)[:, gdim], actions[:, gdim]):
            report("PASS", "round-trip", f"gripper dim {gdim} passes through unnormalized on both sides.")
        else:
            report("FAIL", "round-trip", f"gripper dim {gdim} is altered by (un)normalization!")

    # Proprio: training normalization vs inference normalize_proprio.
    p_stats = stats.get("proprio")
    if p_stats and any(v != 0.0 for v in p_stats.get("q99", [])):
        if states is None:
            rng = np.random.default_rng(1)
            p_lo = np.asarray(p_stats["min"], dtype=np.float64)
            p_hi = np.asarray(p_stats["max"], dtype=np.float64)
            states = rng.uniform(p_lo, p_hi, size=(args.num_roundtrip_samples, len(p_lo)))
        train_p = train_normalize(states, p_stats)
        inf_p = inference_normalize_proprio(states, p_stats)
        diff = np.abs(train_p - inf_p)
        per_dim = diff.max(axis=0)
        bad_dims = np.where(per_dim > 1e-6)[0]
        if bad_dims.size == 0:
            report("PASS", "round-trip", "inference proprio normalization == training proprio normalization.")
        else:
            report("FAIL", "round-trip",
                   f"proprio normalization differs between training and inference on dims "
                   f"{bad_dims.tolist()} (max diff per dim: "
                   f"{np.array2string(per_dim, precision=3)}). "
                   "Known cause: inference normalize_proprio() does not apply the training "
                   "zeros_mask, so constant dims (e.g. the pad dim, min==max) become -1 at "
                   "inference instead of the 0 seen during training.")


# ---------------------------------------------------------------------------
# 5. Timing / chunk consumption
# ---------------------------------------------------------------------------
def check_timing(args, constants_mod):
    train_dt = 1.0 / args.target_hz
    infer_dt = args.steps_per_action / args.deoxys_hz
    chunk = constants_mod.NUM_ACTIONS_CHUNK
    recommended = max(1, round(args.deoxys_hz / args.target_hz))

    report("INFO", "timing",
           f"training action dt = 1/{args.target_hz:g} Hz = {train_dt:.3f} s "
           "(3_convert_data_to_rlds.py --target-hz)")
    report("INFO", "timing",
           f"inference action dt = steps_per_action/deoxys_hz = "
           f"{args.steps_per_action}/{args.deoxys_hz:g} = {infer_dt:.3f} s")
    ratio = infer_dt / train_dt
    if abs(ratio - 1.0) < 0.1:
        report("PASS", "timing", f"inference per-action time matches training dt (ratio {ratio:.2f}).")
    else:
        report("FAIL", "timing",
               f"inference executes each action {ratio:.2f}x the training timestep! "
               f"Use --steps-per-action {recommended} in 5_control_robot_using_VLA.py to "
               f"match the {args.target_hz:g} Hz training data.")
    report("INFO", "timing",
           f"chunk consumption: NUM_ACTIONS_CHUNK={chunk}, full open-loop chunk takes "
           f"{chunk * infer_dt:.2f} s (+ model latency) before re-querying; training chunks "
           f"span {chunk * train_dt:.2f} s of demonstration data. "
           "5_control executes the full chunk open-loop then re-queries, matching the "
           "openvla-oft LIBERO reference; --num-open-loop-steps < chunk re-queries earlier.")
    report("INFO", "timing",
           "note: --control-hz in 5_control only rate-limits the outer query loop "
           "(it sleeps per chunk, not per action) and is a no-op when chunk execution "
           "already exceeds the period.")


def main():
    args = parse_args()
    print("=" * 78)
    print("1) Checkpoint dataset_statistics.json")
    print("=" * 78)
    stats, _ = check_stats_file(args)

    print("\n" + "=" * 78)
    print("2) openvla-oft constants selected at inference time (sys.argv-dependent!)")
    print("=" * 78)
    constants_mod = check_constants(args, stats)

    actions = states = None
    print("\n" + "=" * 78)
    print("3) Recompute dataset statistics from RLDS and compare")
    print("=" * 78)
    if args.skip_dataset:
        report("INFO", "dataset", "skipped (--skip-dataset).")
    elif stats is None:
        report("WARN", "dataset", "skipped (no checkpoint stats to compare against).")
    else:
        actions, states, split_label = load_rlds_arrays(
            args, expected_transitions=stats.get("num_transitions")
        )
        if actions is not None:
            compare_stats(stats["action"], compute_stats(actions), "action")
            if states is not None and "proprio" in stats:
                compare_stats(stats["proprio"], compute_stats(states), "proprio")

    print("\n" + "=" * 78)
    print("4) Normalization round-trip (training formula -> inference formula)")
    print("=" * 78)
    if stats is not None:
        check_roundtrip(args, stats, actions, states)
    else:
        report("WARN", "round-trip", "skipped (no checkpoint stats).")

    print("\n" + "=" * 78)
    print("5) Control frequency and action-chunk consumption")
    print("=" * 78)
    check_timing(args, constants_mod)

    fails = [r for r in _RESULTS if r[0] == "FAIL"]
    warns = [r for r in _RESULTS if r[0] == "WARN"]
    print("\n" + "=" * 78)
    print(f"SUMMARY: {len(fails)} FAIL, {len(warns)} WARN")
    for level, section, message in fails + warns:
        print(f"  [{level}] {section}: {message.splitlines()[0]}")
    print("=" * 78)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
