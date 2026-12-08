"""Offline replay evaluation: predicted vs. ground-truth actions on real demos.

Feeds recorded demo observations (images + proprio) from the RLDS dataset
sequentially through an OpenVLA-OFT checkpoint -- NO robot involved -- and
compares the predicted action chunks against the ground-truth demonstrator
actions. This separates "model problem" from "deployment/robot problem":

  * predictions match GT closely  -> the model is fine; the live failure is in
    the deployment gap (camera pose/lighting/scene vs. recordings, OSC tracking,
    action execution timing, ...).
  * predictions are far from GT   -> the problem is the model / training setup,
    and no amount of robot-side tuning will fix it.

Mirrors the exact model-side pipeline of 5_control_robot_using_VLA.py
(same get_vla_action code path, image preprocessing, proprio normalization),
so pass the SAME flags you use at deployment: --use-oft, --use-proprio,
--center-crop, --num-images-in-input, --use-l1-regression/--use-diffusion,
--use-film.

Supports both model families (same convention as 5_control_robot_using_VLA.py):
  * default: vanilla fine-tuned OpenVLA (openvla/ codebase) -- single
    third-person image, discrete action tokens, one action per query.
  * --use-oft: OpenVLA-OFT (openvla-oft/ codebase) -- continuous action
    chunks, optional wrist image / proprio / FiLM.

Example OFT (held-out val split):
    python 7_replay_eval_openvla.py \
        --model runs/finetune/oft/<run_dir> \
        --split val --num-episodes 3 \
        --use-oft --num-images-in-input 2 --use-proprio --center-crop

Example vanilla OpenVLA (single third-person view):
    python 7_replay_eval_openvla.py \
        --model runs/finetune/<run_dir> \
        --split val --num-episodes 3 --center-crop

Outputs, per episode:
  * a PNG plotting predicted vs. GT for all 7 action dims + integrated XYZ path
  * per-dimension MAE / gripper accuracy (also vs. a constant-mean baseline)
and an aggregate metrics summary (printed + metrics.json).
"""

# Must come before any prismatic/experiments import: shadow installed packages
# with the matching local codebase (same as 5_control_robot_using_VLA.py).
# Both openvla/ and openvla-oft/ ship `prismatic` and `experiments` packages;
# only the one matching the checkpoint family may be importable.
import faulthandler
import os
import sys

faulthandler.enable(file=sys.stderr)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_USE_OFT = "--use-oft" in sys.argv
sys.path.insert(0, os.path.join(_SCRIPT_DIR, "openvla-oft" if _USE_OFT else "openvla"))

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

# In this environment `import tensorflow` followed by `import torchvision`
# segfaults, while the reverse order works. Import torch+torchvision BEFORE
# tensorflow (torchvision is pulled in later by prismatic/timm otherwise).
import torch  # noqa: E402
import torchvision  # noqa: F401, E402

import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

import argparse
import glob
import importlib.util
import json
import time

# openvla-oft's openvla_utils imports json_numpy (only needed for its remote
# inference server); stub it if absent so offline replay works without it.
if importlib.util.find_spec("json_numpy") is None:
    import types

    _stub = types.ModuleType("json_numpy")
    _stub.patch = lambda: None
    sys.modules["json_numpy"] = _stub

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow_datasets as tfds

ACTION_DIM_LABELS = ["dx [m]", "dy [m]", "dz [m]", "droll [rad]", "dpitch [rad]", "dyaw [rad]", "gripper"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=str, required=True,
                        help="OpenVLA-OFT checkpoint directory.")
    parser.add_argument("--unnorm-key", type=str, default=None,
                        help="Un-normalization key. Default: sole key in the checkpoint's "
                        "dataset_statistics.json.")
    parser.add_argument("--rlds-data-dir", type=str, default="vla_data/rlds")
    parser.add_argument("--dataset-name", type=str, default=None,
                        help="RLDS dataset name. Default: same as --unnorm-key.")
    parser.add_argument("--split", type=str, default="val",
                        help="Split to replay (default: val; falls back to train if absent).")
    parser.add_argument("--num-episodes", type=int, default=3,
                        help="Number of episodes to replay. Default: 3.")
    parser.add_argument("--episodes", type=int, nargs="*", default=None,
                        help="Explicit episode indices within the split (overrides --num-episodes).")
    parser.add_argument("--stride", type=int, default=None,
                        help="Steps between policy queries. Default: NUM_ACTIONS_CHUNK "
                        "(mimics open-loop deployment). Use 1 for a dense evaluation.")
    parser.add_argument("--instruction", type=str, default=None,
                        help="Override the dataset's language_instruction.")
    parser.add_argument("--output-dir", type=str, default="logs/replay_eval")
    parser.add_argument("--use-oft", action="store_true",
                        help="Evaluate an OpenVLA-OFT checkpoint (openvla-oft/ codebase). "
                        "Without this flag, a vanilla fine-tuned OpenVLA checkpoint is "
                        "evaluated (openvla/ codebase, single image, 1 action per query).")
    # OFT flags -- MIRROR YOUR DEPLOYMENT COMMAND.
    parser.add_argument("--use-proprio", action="store_true")
    parser.add_argument("--use-film", action="store_true")
    parser.add_argument("--use-l1-regression", action="store_true")
    parser.add_argument("--use-diffusion", action="store_true")
    parser.add_argument("--center-crop", action="store_true")
    parser.add_argument("--num-images-in-input", type=int, default=1)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--num-diffusion-steps-train", type=int, default=50)
    parser.add_argument("--num-diffusion-steps-inference", type=int, default=50)
    args = parser.parse_args()
    if args.use_oft:
        if not (args.use_l1_regression or args.use_diffusion):
            args.use_l1_regression = True  # OFT default, same as 5_control.
    else:
        bad = [f for f in ("use_proprio", "use_film", "use_l1_regression", "use_diffusion")
               if getattr(args, f)]
        assert not bad, f"--{bad[0].replace('_', '-')} requires --use-oft"
        assert args.num_images_in_input == 1, "--num-images-in-input > 1 requires --use-oft"
    return args


def load_model(args):
    """Load the model + components exactly like 5_control_robot_using_VLA.py.

    Returns (cfg, vla, processor, action_head, proprio_projector,
    noisy_action_projector, chunk_size); the three extra components are None
    and chunk_size is 1 for a vanilla (non-OFT) OpenVLA checkpoint.
    """
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        pretrained_checkpoint=os.path.abspath(args.model),
        use_oft=args.use_oft,
        use_l1_regression=args.use_l1_regression,
        use_diffusion=args.use_diffusion,
        num_diffusion_steps_train=args.num_diffusion_steps_train,
        num_diffusion_steps_inference=args.num_diffusion_steps_inference,
        use_film=args.use_film,
        num_images_in_input=args.num_images_in_input,
        use_proprio=args.use_proprio,
        center_crop=args.center_crop,
        lora_rank=args.lora_rank,
        load_in_8bit=False,
        load_in_4bit=False,
        unnorm_key=args.unnorm_key,
    )

    action_head = proprio_projector = noisy_action_projector = None
    if args.use_oft:
        from experiments.robot.openvla_utils import (
            get_action_head,
            get_processor,
            get_proprio_projector,
            get_vla,
        )
        from prismatic.vla.constants import NUM_ACTIONS_CHUNK, PROPRIO_DIM

        chunk_size = NUM_ACTIONS_CHUNK
        cwd = os.getcwd()
        os.chdir(os.path.join(_SCRIPT_DIR, "openvla-oft"))
        try:
            vla = get_vla(cfg)
        finally:
            os.chdir(cwd)
        processor = get_processor(cfg)
        action_head = get_action_head(cfg, llm_dim=vla.llm_dim)
        if args.use_proprio:
            proprio_projector = get_proprio_projector(cfg, llm_dim=vla.llm_dim,
                                                      proprio_dim=PROPRIO_DIM)
        if args.use_diffusion:
            from experiments.robot.openvla_utils import get_noisy_action_projector
            noisy_action_projector = get_noisy_action_projector(cfg, llm_dim=vla.llm_dim)
    else:
        # Vanilla OpenVLA: openvla/ codebase, discrete action tokens, 1 action
        # per query, single third-person image.
        from experiments.robot.openvla_utils import get_processor, get_vla

        chunk_size = 1
        vla = get_vla(cfg)
        processor = get_processor(cfg)

    if args.unnorm_key is None:
        keys = list(vla.norm_stats.keys())
        assert len(keys) == 1, f"--unnorm-key required, stats file has keys {keys}"
        args.unnorm_key = cfg.unnorm_key = keys[0]
        print(f"--unnorm-key not given; using sole key '{args.unnorm_key}'")
    assert args.unnorm_key in vla.norm_stats, (
        f"--unnorm-key '{args.unnorm_key}' not in norm_stats {list(vla.norm_stats.keys())}"
    )
    return cfg, vla, processor, action_head, proprio_projector, noisy_action_projector, chunk_size


def load_episodes(args):
    """Yield (episode_index, dict of stacked arrays) for the selected episodes."""
    name = args.dataset_name or args.unnorm_key
    ds_root = os.path.join(args.rlds_data_dir, name)
    version_dirs = sorted(glob.glob(os.path.join(ds_root, "*", "dataset_info.json")))
    assert version_dirs, f"No RLDS dataset found under '{ds_root}'"
    builder = tfds.builder_from_directory(os.path.dirname(version_dirs[-1]))
    splits = list(builder.info.splits.keys())
    split = args.split if args.split in splits else splits[0]
    if split != args.split:
        print(f"Split '{args.split}' not found (available: {splits}); using '{split}'.")
    print(f"Replaying split '{split}' ({builder.info.splits[split].num_examples} episodes).")

    wanted = set(args.episodes) if args.episodes else None
    count = 0
    for ep_idx, ep in enumerate(builder.as_dataset(split=split)):
        if wanted is not None and ep_idx not in wanted:
            continue
        if wanted is None and count >= args.num_episodes:
            break
        steps = list(tfds.as_numpy(ep["steps"]))
        episode = {
            "image": np.stack([s["observation"]["image"] for s in steps]),
            "wrist_image": np.stack([s["observation"]["wrist_image"] for s in steps])
            if "wrist_image" in steps[0]["observation"] else None,
            "state": np.stack([s["observation"]["state"] for s in steps]),
            "action": np.stack([s["action"] for s in steps]).astype(np.float64),
            "instruction": steps[0]["language_instruction"].decode("utf-8"),
        }
        yield ep_idx, episode
        count += 1


def predict_episode(args, model_bundle, episode, chunk_size):
    """Query the policy along the episode; return (pred[T,7], query_starts)."""
    from experiments.robot.openvla_utils import get_vla_action  # family-specific module

    cfg, vla, processor, action_head, proprio_projector, noisy_action_projector, _ = model_bundle
    T = len(episode["action"])
    stride = args.stride or chunk_size
    instruction = args.instruction or episode["instruction"]

    pred = np.full((T, episode["action"].shape[1]), np.nan)
    query_starts = []
    t0 = time.time()
    for t in range(0, T, stride):
        obs = {"full_image": episode["image"][t]}
        if cfg.num_images_in_input > 1:
            assert episode["wrist_image"] is not None, (
                "--num-images-in-input 2 but the dataset has no wrist_image"
            )
            obs["wrist_image"] = episode["wrist_image"][t]
        if cfg.use_proprio:
            # Raw dataset state; get_vla_action() normalizes it internally,
            # exactly as at deployment.
            obs["state"] = episode["state"][t].astype(np.float64)
        if cfg.use_oft:
            actions = get_vla_action(
                cfg, vla, processor, obs, instruction,
                action_head=action_head,
                proprio_projector=proprio_projector,
                noisy_action_projector=noisy_action_projector,
                use_film=cfg.use_film,
            )
        else:
            # Vanilla OpenVLA: single action per query (openvla/ codebase
            # signature); handles center-crop + prompt template internally.
            actions = [get_vla_action(
                vla, processor, cfg.pretrained_checkpoint, obs, instruction,
                cfg.unnorm_key, center_crop=cfg.center_crop,
            )]
        query_starts.append(t)
        for i, a in enumerate(actions):
            if t + i < T and np.isnan(pred[t + i]).all():
                pred[t + i] = np.asarray(a, dtype=np.float64)
    print(f"  {len(query_starts)} policy queries in {time.time() - t0:.1f} s "
          f"(chunk={chunk_size}, stride={stride}), instruction: {instruction!r}")
    return pred, query_starts


def episode_metrics(pred, gt, mean_action):
    """Per-dim MAE (valid predictions only), gripper accuracy, and baseline MAE."""
    valid = ~np.isnan(pred).any(axis=1)
    p, g = pred[valid], gt[valid]
    mae = np.abs(p - g).mean(axis=0)
    baseline_mae = np.abs(mean_action - g).mean(axis=0)
    grip_acc = float(np.mean((p[:, 6] > 0.5) == (g[:, 6] > 0.5)))
    return {"mae": mae, "baseline_mae": baseline_mae, "gripper_acc": grip_acc,
            "num_steps": int(valid.sum())}


def plot_episode(pred, gt, query_starts, ep_idx, metrics, out_path):
    T = len(gt)
    x = np.arange(T)
    fig, axes = plt.subplots(4, 2, figsize=(14, 12), sharex=True)
    axes = axes.flatten()
    for d in range(7):
        ax = axes[d]
        ax.plot(x, gt[:, d], label="ground truth", color="k", lw=1.2)
        ax.plot(x, pred[:, d], label="predicted", color="tab:red", lw=1.0, alpha=0.85)
        if len(query_starts) < T:  # skip when querying every step (pure clutter)
            for q in query_starts:
                ax.axvline(q, color="gray", lw=0.4, alpha=0.35)
        ax.set_ylabel(ACTION_DIM_LABELS[d])
        ax.set_title(f"MAE={metrics['mae'][d]:.4f} (baseline {metrics['baseline_mae'][d]:.4f})",
                     fontsize=9)
        if d == 0:
            ax.legend(loc="upper right", fontsize=8)
    # Integrated XYZ path: cumulative sum of translation deltas -> shows drift.
    ax = axes[7]
    valid = ~np.isnan(pred).any(axis=1)
    for d, (lbl, c) in enumerate(zip("xyz", ["tab:blue", "tab:orange", "tab:green"])):
        ax.plot(x, np.cumsum(gt[:, d]), color=c, lw=1.2, label=f"GT {lbl}")
        p = np.where(valid, pred[:, d], 0.0)
        ax.plot(x, np.cumsum(p), color=c, lw=1.0, ls="--", alpha=0.85, label=f"pred {lbl}")
    ax.set_ylabel("integrated pos [m]")
    ax.set_xlabel("timestep")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    ax.set_title(f"gripper acc={metrics['gripper_acc']:.2%}", fontsize=9)
    fig.suptitle(f"Episode {ep_idx}: predicted vs. ground-truth actions (open-loop replay)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"  plot saved to {out_path}")


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available; this will be extremely slow.")

    model_bundle = load_model(args)
    cfg = model_bundle[0]
    vla = model_bundle[1]
    chunk_size = model_bundle[6]

    stats = vla.norm_stats[args.unnorm_key]["action"]
    mean_action = np.asarray(stats["mean"], dtype=np.float64)
    q_range = np.asarray(stats["q99"], dtype=np.float64) - np.asarray(stats["q01"], dtype=np.float64)

    run_name = os.path.basename(os.path.normpath(args.model))
    out_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)

    all_metrics = []
    for ep_idx, episode in load_episodes(args):
        print(f"Episode {ep_idx}: {len(episode['action'])} steps")
        pred, query_starts = predict_episode(args, model_bundle, episode, chunk_size)
        m = episode_metrics(pred, episode["action"], mean_action)
        plot_episode(pred, episode["action"], query_starts, ep_idx, m,
                     os.path.join(out_dir, f"episode_{ep_idx:03d}.png"))
        all_metrics.append((ep_idx, m))
        rel = m["mae"][:6] / (q_range[:6] / 2)
        print(f"  MAE per dim:      {np.array2string(m['mae'], precision=4, suppress_small=True)}")
        print(f"  baseline (mean):  {np.array2string(m['baseline_mae'], precision=4, suppress_small=True)}")
        print(f"  MAE / (q99-q01)/2 (translation+rotation): "
              f"{np.array2string(rel, precision=2)}  <- ~1.0 means 'as bad as guessing'")
        print(f"  gripper accuracy: {m['gripper_acc']:.2%}")

    if not all_metrics:
        print("No episodes evaluated.")
        return

    mae_stack = np.stack([m["mae"] for _, m in all_metrics])
    base_stack = np.stack([m["baseline_mae"] for _, m in all_metrics])
    summary = {
        "episodes": [int(i) for i, _ in all_metrics],
        "mae_per_dim_mean": mae_stack.mean(axis=0).tolist(),
        "baseline_mae_per_dim_mean": base_stack.mean(axis=0).tolist(),
        "gripper_acc_mean": float(np.mean([m["gripper_acc"] for _, m in all_metrics])),
        "action_dim_labels": ACTION_DIM_LABELS,
        "flags": {k: getattr(args, k) for k in
                  ("use_oft", "use_proprio", "use_film", "use_l1_regression",
                   "use_diffusion", "center_crop", "num_images_in_input",
                   "stride", "split")},
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"AGGREGATE over {len(all_metrics)} episode(s):")
    print(f"  MAE per dim:     {np.array2string(mae_stack.mean(axis=0), precision=4, suppress_small=True)}")
    print(f"  baseline:        {np.array2string(base_stack.mean(axis=0), precision=4, suppress_small=True)}")
    print(f"  gripper acc:     {summary['gripper_acc_mean']:.2%}")
    print(f"  outputs in:      {out_dir}/")
    print("=" * 70)
    print("Interpretation: MAE well below the constant-mean baseline (and small relative\n"
          "to (q99-q01)/2) on these replays => model is fine; investigate the deployment\n"
          "gap (camera view/lighting/scene, OSC tracking, execution timing). MAE close to\n"
          "or above baseline => model/training problem.")


if __name__ == "__main__":
    main()
