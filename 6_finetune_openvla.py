#!/usr/bin/env python
"""
6_finetune_openvla.py

LoRA fine-tuning of an OpenVLA checkpoint on an RLDS dataset produced by
3_convert_data_to_rlds.py (or combine_rlds_datasets.py).

What this script does automatically:
  1. Validates that the RLDS dataset exists under --data-root-dir.
  2. Registers the dataset with the selected backend's data-loading pipeline
     (configs.py, transforms.py, mixtures.py) if not already present.
  3. Launches fine-tuning via `torchrun openvla/vla-scripts/finetune.py`
     (or `openvla-oft/vla-scripts/finetune.py` when --use-oft is given).

Backends:
  default   : original OpenVLA next-token-prediction fine-tuning.
  --use-oft : OpenVLA-OFT (parallel decoding + action chunking, continuous
              actions via L1 regression by default, optional proprio/FiLM).
              Requires LoRA (no --no-lora) and does not support
              --use-quantization.

Assumed dataset schema (produced by 3_convert_data_to_rlds.py):
  observation.image        → primary RGB camera   ("image" key, HxWx3 uint8)
  observation.wrist_image  → wrist RGB camera     (optional; present when the
                             dataset was built with --wrist-cam-index)
  observation.state        → 8-dim POS_EULER      [xyz(3), euler_rpy(3), pad(1), gripper(1)]
  action                   → 7-dim EEF_POS        [dxyz(3), d_euler_rpy(3), gripper(1)]
  language_instruction     → str (per step)

Examples:
    # Basic single-GPU run:
    python 6_finetune_openvla.py \\
        --dataset-name openteach_franka \\
        --data-root-dir vla_data/rlds \\
        --run-root-dir runs/finetune

    # Multi-GPU (4 GPUs):
    python 6_finetune_openvla.py \\
        --dataset-name openteach_franka \\
        --data-root-dir vla_data/rlds \\
        --run-root-dir runs/finetune \\
        --num-gpus 4

    # Fine-tune with the OpenVLA-OFT pipeline instead:
    python 6_finetune_openvla.py \\
        --dataset-name openteach_franka \\
        --data-root-dir vla_data/rlds \\
        --use-oft

    # Inspect what would happen without running anything:
    python 6_finetune_openvla.py \\
        --dataset-name openteach_franka \\
        --data-root-dir vla_data/rlds \\
        --dry-run

Notes:
  - Run inside the same conda/venv environment as openvla (needs peft, transformers,
    torch, etc.).  The environment at .venv/ should already have these.
  - Fine-tuned checkpoints are saved to --run-root-dir/<experiment-id>/.
  - A dataset_statistics.json is written alongside the checkpoint; keep it next to
    the weights when running inference with 5_control_robot_using_VLA.py.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (relative to this script's directory)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent


def get_backend_paths(use_oft: bool) -> dict:
    """Resolve submodule paths for the selected fine-tuning backend."""
    root = SCRIPT_DIR / ("openvla-oft" if use_oft else "openvla")
    oxe_dir = root / "prismatic" / "vla" / "datasets" / "rlds" / "oxe"
    return {
        "root": root,
        "finetune_script": root / "vla-scripts" / "finetune.py",
        "configs": oxe_dir / "configs.py",
        "transforms": oxe_dir / "transforms.py",
        "mixtures": oxe_dir / "mixtures.py",
    }


# ---------------------------------------------------------------------------
# Dataset registration helpers
# ---------------------------------------------------------------------------

def _dataset_in_file(dataset_name: str, file: Path) -> bool:
    return f'"{dataset_name}"' in file.read_text()


def _dataset_has_wrist_image(dataset_dir: Path) -> bool:
    """Check the prepared TFDS dataset's features for a 'wrist_image' observation."""
    for features_file in dataset_dir.rglob("features.json"):
        if '"wrist_image"' in features_file.read_text():
            return True
    return False


def _register_in_configs(dataset_name: str, configs_file: Path, dry_run: bool, has_wrist: bool) -> None:
    """Append an entry to OXE_DATASET_CONFIGS for the given dataset name."""
    wrist_key = '"wrist_image"' if has_wrist else "None"
    entry = textwrap.dedent(f"""
    "{dataset_name}": {{
        "image_obs_keys": {{"primary": "image", "secondary": None, "wrist": {wrist_key}}},
        "depth_obs_keys": {{"primary": None, "secondary": None, "wrist": None}},
        "state_obs_keys": ["state"],
        "state_encoding": StateEncoding.POS_EULER,
        "action_encoding": ActionEncoding.EEF_POS,
    }},
    """)
    # Insert before the closing brace of OXE_DATASET_CONFIGS
    src = configs_file.read_text()
    # Find the last closing brace of the dict
    insert_marker = "\n}\n"
    if insert_marker not in src:
        raise RuntimeError(
            f"Could not locate the closing brace of OXE_DATASET_CONFIGS in {configs_file}. "
            "Please add the entry manually."
        )
    new_src = src.replace(insert_marker, f"{entry}{insert_marker}", 1)
    if dry_run:
        print(f"[dry-run] Would add to {configs_file}:\n{entry}")
    else:
        configs_file.write_text(new_src)
        print(f"  [configs.py] Registered '{dataset_name}'.")


def _register_in_transforms(dataset_name: str, transforms_file: Path, dry_run: bool) -> None:
    """Add a passthrough transform function and register it."""
    fn_name = f"{dataset_name}_dataset_transform"
    # Build the function source (already correct format – no remapping needed)
    fn_src = textwrap.dedent(f"""

def {fn_name}(trajectory: Dict[str, Any]) -> Dict[str, Any]:
    \"\"\"Passthrough transform for '{dataset_name}'.

    The RLDS dataset produced by 3_convert_data_to_rlds.py already stores:
      - trajectory[\"action\"]               : (T, 7) float32 EEF_POS
      - trajectory[\"language_instruction\"] : (T,)  string
    No remapping is required.
    \"\"\"
    return trajectory

""")
    # Registration entry for OXE_STANDARDIZATION_TRANSFORMS
    reg_entry = f'    "{dataset_name}": {fn_name},\n'

    src = transforms_file.read_text()

    # 1. Append the function before OXE_STANDARDIZATION_TRANSFORMS dict
    insert_fn_marker = "\nOXE_STANDARDIZATION_TRANSFORMS"
    if insert_fn_marker not in src:
        raise RuntimeError(
            f"Could not locate OXE_STANDARDIZATION_TRANSFORMS in {transforms_file}. "
            "Please add the transform manually."
        )
    src = src.replace(insert_fn_marker, f"{fn_src}{insert_fn_marker}", 1)

    # 2. Add to the dict before its closing brace
    close_marker = "\n}\n"
    if close_marker not in src:
        raise RuntimeError(
            f"Could not locate the closing brace of OXE_STANDARDIZATION_TRANSFORMS in {transforms_file}. "
            "Please add the entry manually."
        )
    src = src.replace(close_marker, f"{reg_entry}{close_marker}", 1)

    if dry_run:
        print(f"[dry-run] Would add transform '{fn_name}' to {transforms_file}.")
    else:
        transforms_file.write_text(src)
        print(f"  [transforms.py] Registered '{fn_name}'.")


def _register_in_mixtures(dataset_name: str, mixtures_file: Path, dry_run: bool) -> None:
    """Add a single-dataset mixture entry."""
    entry = textwrap.dedent(f"""
    # === {dataset_name} ===
    "{dataset_name}": [
        ("{dataset_name}", 1.0),
    ],
""")
    src = mixtures_file.read_text()
    # Insert before the closing brace of OXE_NAMED_MIXTURES
    close_marker = "\n}\n"
    if close_marker not in src:
        raise RuntimeError(
            f"Could not locate the closing brace of OXE_NAMED_MIXTURES in {mixtures_file}. "
            "Please add the entry manually."
        )
    new_src = src.replace(close_marker, f"{entry}{close_marker}", 1)
    if dry_run:
        print(f"[dry-run] Would add mixture '{dataset_name}' to {mixtures_file}.")
    else:
        mixtures_file.write_text(new_src)
        print(f"  [mixtures.py] Registered mixture '{dataset_name}'.")


def register_dataset(dataset_name: str, paths: dict, dry_run: bool, has_wrist: bool) -> None:
    """Register the dataset in all three backend config files if needed."""
    any_added = False

    if not _dataset_in_file(dataset_name, paths["configs"]):
        _register_in_configs(dataset_name, paths["configs"], dry_run, has_wrist)
        any_added = True
    else:
        print(f"  [configs.py]   '{dataset_name}' already registered – skipping.")
        if has_wrist:
            # The entry may predate the wrist camera. Check that the existing
            # registration actually maps the wrist view; otherwise it would be
            # silently dropped during fine-tuning.
            src = paths["configs"].read_text()
            entry_start = src.index(f'"{dataset_name}"')
            entry_src = src[entry_start : src.index("}", entry_start)]
            if '"wrist": "wrist_image"' not in entry_src:
                print(
                    f"  WARNING: '{dataset_name}' is registered with \"wrist\": None but the "
                    "dataset contains 'wrist_image'.\n"
                    f"  Edit {paths['configs']} and set \"wrist\": \"wrist_image\" for this entry, "
                    "or the wrist view will be ignored."
                )

    if not _dataset_in_file(dataset_name, paths["transforms"]):
        _register_in_transforms(dataset_name, paths["transforms"], dry_run)
        any_added = True
    else:
        print(f"  [transforms.py] '{dataset_name}' already registered – skipping.")

    if not _dataset_in_file(dataset_name, paths["mixtures"]):
        _register_in_mixtures(dataset_name, paths["mixtures"], dry_run)
        any_added = True
    else:
        print(f"  [mixtures.py]  '{dataset_name}' already registered – skipping.")

    if not any_added:
        print("  Dataset already fully registered.")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Dataset
    parser.add_argument(
        "--dataset-name",
        required=True,
        help="TFDS dataset name (directory name under --data-root-dir, e.g. 'openteach_franka').",
    )
    parser.add_argument(
        "--data-root-dir",
        default=str(SCRIPT_DIR / "vla_data" / "rlds"),
        help="Root directory containing the RLDS dataset(s). "
             "Default: vla_data/rlds (relative to this script).",
    )

    # Backend
    parser.add_argument(
        "--use-oft",
        action="store_true",
        help="Fine-tune with the OpenVLA-OFT pipeline (openvla-oft/ submodule) instead of the "
             "original OpenVLA one. Continuous actions (L1 regression), action chunking, and "
             "optional proprio/FiLM inputs. Requires LoRA; incompatible with --use-quantization.",
    )

    # Model
    parser.add_argument(
        "--vla-path",
        default="openvla/openvla-7b",
        help="HuggingFace Hub model ID or path to a local fine-tuned checkpoint. "
             "Default: openvla/openvla-7b",
    )
    parser.add_argument(
        "--unnorm-key",
        default=None,
        help="Dataset statistics key used for action un-normalization at inference time. "
             "Defaults to --dataset-name. Override only if the checkpoint was trained with "
             "a different key (e.g. 'bridge_orig' for the base openvla-7b).",
    )

    # Output
    parser.add_argument(
        "--run-root-dir",
        default=str(SCRIPT_DIR / "runs" / "finetune"),
        help="Directory to save fine-tuning logs and checkpoints. "
             "Default: runs/finetune (relative to this script).",
    )
    parser.add_argument(
        "--adapter-tmp-dir",
        default=str(SCRIPT_DIR / "runs" / "adapter-tmp"),
        help="Temporary directory for LoRA adapter weights before merging "
             "(original OpenVLA backend only).",
    )

    # Training hyper-parameters
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Per-GPU batch size. Reduce if OOM (e.g. 8 for a 48 GB GPU). Default: 16.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10_000,
        help="Maximum number of gradient steps. Default: 10 000.",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=2_000,
        help="Save a checkpoint every N gradient steps (maps to --save_freq for --use-oft). "
             "Default: 2 000.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=5e-4,
        help="Peak learning rate. Default: 5e-4.",
    )
    parser.add_argument(
        "--grad-accumulation-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps. Default: 1.",
    )
    parser.add_argument(
        "--shuffle-buffer-size",
        type=int,
        default=10_000,
        help="RLDS shuffle buffer size. Reduce to ~10 000 if RAM is limited. Default: 100 000.",
    )
    parser.add_argument(
        "--image-aug",
        action="store_true",
        help="Enable random-crop image augmentation during training.",
    )

    # LoRA
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=32,
        help="LoRA rank. Default: 32.",
    )
    parser.add_argument(
        "--use-quantization",
        action="store_true",
        help="Enable 4-bit quantization (reduces VRAM but may hurt performance).",
    )
    parser.add_argument(
        "--no-lora",
        action="store_true",
        help="Disable LoRA and perform full fine-tuning (requires significantly more VRAM). "
             "Not supported with --use-oft.",
    )

    # OpenVLA-OFT specific (ignored unless --use-oft is given)
    parser.add_argument(
        "--num-images-in-input",
        type=int,
        default=1,
        help="[OFT] Number of camera images per step (1 = primary only, 2 = + wrist). "
             "Use 2 for datasets built with 3_convert_data_to_rlds.py --wrist-cam-index. Default: 1.",
    )
    parser.add_argument(
        "--no-proprio",
        dest="use_proprio",
        action="store_false",
        default=True,
        help="[OFT] Disable the proprioceptive state input (enabled by default; the dataset's "
             "8-dim state matches the default PROPRIO_DIM=8).",
    )
    parser.add_argument(
        "--use-film",
        action="store_true",
        help="[OFT] Use FiLM language-vision conditioning.",
    )
    parser.add_argument(
        "--use-diffusion",
        action="store_true",
        help="[OFT] Use a diffusion action head instead of the default L1 regression head.",
    )
    parser.add_argument(
        "--lr-warmup-steps",
        type=int,
        default=0,
        help="[OFT] Linear learning-rate warmup steps. Default: 0.",
    )
    parser.add_argument(
        "--run-id-note",
        default=None,
        help="[OFT] Extra note appended to the experiment run ID.",
    )
    parser.add_argument(
        "--wandb-log-freq",
        type=int,
        default=10,
        help="[OFT] W&B logging frequency in gradient steps. Default: 10.",
    )
    parser.add_argument(
        "--use-val-set",
        action="store_true",
        help="[OFT] Use a validation set and log validation metrics. Requires the RLDS dataset "
             "to have both 'train' and 'val' splits.",
    )
    parser.add_argument(
        "--val-freq",
        type=int,
        default=10_000,
        help="[OFT] Validation logging frequency in gradient steps (when --use-val-set). "
             "Default: 10 000.",
    )
    parser.add_argument(
        "--no-merge-lora",
        dest="merge_lora_during_training",
        action="store_false",
        default=True,
        help="[OFT] Do not merge LoRA weights into the base model when saving checkpoints "
             "(merging can be very slow on some machines; merge the final checkpoint offline instead). "
             "Default: merging enabled.",
    )

    # Compute
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=1,
        help="Number of GPUs to use via torchrun DDP. Default: 1.",
    )

    # W&B
    parser.add_argument(
        "--wandb-project",
        default="openvla",
        help="Weights & Biases project name. Default: openvla.",
    )
    parser.add_argument(
        "--wandb-entity",
        default="",
        help="Weights & Biases entity (team/username). Leave empty to use your default entity.",
    )

    # Misc
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print registration changes and the torchrun command without executing anything.",
    )
    parser.add_argument(
        "--skip-register",
        action="store_true",
        help="Skip automatic dataset registration (use if already registered manually).",
    )
    parser.add_argument(
        "--save-latest-only",
        action="store_true",
        default=True,
        help="Keep only the latest checkpoint (saves disk space). Default: True.",
    )
    parser.add_argument(
        "--save-all-checkpoints",
        dest="save_latest_only",
        action="store_false",
        help="Save every checkpoint instead of only the latest.",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # Validate dataset name
    if not re.fullmatch(r"[a-z][a-z0-9_]*", args.dataset_name):
        sys.exit(
            f"ERROR: --dataset-name '{args.dataset_name}' must be lowercase letters, "
            "digits, and underscores, and must start with a letter."
        )

    data_root_dir = Path(args.data_root_dir).expanduser().resolve()
    dataset_dir = data_root_dir / args.dataset_name

    backend = "OpenVLA-OFT" if args.use_oft else "OpenVLA"
    paths = get_backend_paths(args.use_oft)

    # OFT-specific guards
    if args.use_oft:
        if args.no_lora:
            sys.exit("ERROR: --no-lora is not supported with --use-oft (openvla-oft requires LoRA).")
        if args.use_quantization:
            sys.exit("ERROR: --use-quantization is not supported with --use-oft.")
    else:
        if args.use_val_set:
            sys.exit("ERROR: --use-val-set is only supported with --use-oft.")

    if args.use_oft:
        for marker in ("libero", "aloha", "bridge"):
            if marker in args.dataset_name:
                print(
                    f"WARNING: dataset name contains '{marker}' – openvla-oft selects its robot-platform "
                    "constants (ACTION_DIM / PROPRIO_DIM / NUM_ACTIONS_CHUNK) by substring-matching the "
                    "command line and may pick unintended values "
                    "(see openvla-oft/prismatic/vla/constants.py)."
                )

    print(f"\n=== {backend} Fine-Tuning: '{args.dataset_name}' ===\n")

    # ------------------------------------------------------------------
    # 1. Validate dataset exists
    # ------------------------------------------------------------------
    if not dataset_dir.is_dir():
        sys.exit(
            f"ERROR: Dataset directory not found: {dataset_dir}\n"
            f"Run 3_convert_data_to_rlds.py first to build the RLDS dataset."
        )
    # Look for a dataset_info.json to confirm it is a valid TFDS dataset
    info_files = list(dataset_dir.rglob("dataset_info.json"))
    if not info_files:
        sys.exit(
            f"ERROR: No dataset_info.json found under {dataset_dir}. "
            "The directory does not appear to contain a valid TFDS/RLDS dataset."
        )
    print(f"[1/3] Dataset found at: {dataset_dir}")

    # If validation is requested, the dataset must contain both 'train' and 'val' splits.
    if args.use_val_set:
        splits = set()
        for info_file in info_files:
            try:
                info = json.loads(info_file.read_text())
            except json.JSONDecodeError:
                continue
            splits.update(s.get("name") for s in info.get("splits", []))
        if not {"train", "val"} <= splits:
            sys.exit(
                f"ERROR: --use-val-set requires the dataset to have both 'train' and 'val' splits, "
                f"but found: {sorted(splits) if splits else 'none'}.\n"
                "Use resplit_rlds_dataset.py to create a 'val' split first."
            )
        print(f"      Dataset has 'train' and 'val' splits (found: {sorted(splits)}).")

    # Detect whether the dataset contains a wrist camera view.
    has_wrist = _dataset_has_wrist_image(dataset_dir)
    if has_wrist:
        print("      Dataset contains a 'wrist_image' observation.")
    if args.use_oft:
        if args.num_images_in_input > 1 and not has_wrist:
            sys.exit(
                f"ERROR: --num-images-in-input {args.num_images_in_input} requires a wrist camera, "
                "but the dataset has no 'wrist_image' observation.\n"
                "Rebuild it with 3_convert_data_to_rlds.py --wrist-cam-index 1."
            )
        if args.num_images_in_input == 1 and has_wrist:
            print(
                "WARNING: dataset contains 'wrist_image' but --num-images-in-input is 1 – "
                "the wrist view will be IGNORED during fine-tuning. "
                "Pass --num-images-in-input 2 to use it."
            )

    # ------------------------------------------------------------------
    # 2. Validate backend submodule
    # ------------------------------------------------------------------
    if not paths["finetune_script"].is_file():
        sys.exit(
            f"ERROR: Fine-tuning script not found: {paths['finetune_script']}\n"
            f"Ensure the {paths['root'].name}/ directory contains the full repository."
        )
    for cfg_file in (paths["configs"], paths["transforms"], paths["mixtures"]):
        if not cfg_file.is_file():
            sys.exit(f"ERROR: Expected {backend} config file not found: {cfg_file}")

    # ------------------------------------------------------------------
    # 3. Register dataset in backend config files
    # ------------------------------------------------------------------
    if args.skip_register:
        print("[2/3] Skipping dataset registration (--skip-register).")
    else:
        print(f"[2/3] Registering dataset with the {backend} data pipeline ...")
        register_dataset(args.dataset_name, paths, dry_run=args.dry_run, has_wrist=has_wrist)

    # ------------------------------------------------------------------
    # 4. Build and launch the torchrun command
    # ------------------------------------------------------------------
    run_root_dir = Path(args.run_root_dir).expanduser().resolve()
    adapter_tmp_dir = Path(args.adapter_tmp_dir).expanduser().resolve()
    unnorm_key = args.unnorm_key or args.dataset_name

    torchrun_cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone",
        "--nnodes", "1",
        f"--nproc-per-node={args.num_gpus}",
        str(paths["finetune_script"]),
        f"--vla_path={args.vla_path}",
        f"--data_root_dir={data_root_dir}",
        f"--dataset_name={args.dataset_name}",
        f"--run_root_dir={run_root_dir}",
        f"--batch_size={args.batch_size}",
        f"--max_steps={args.max_steps}",
        f"--learning_rate={args.learning_rate}",
        f"--grad_accumulation_steps={args.grad_accumulation_steps}",
        f"--shuffle_buffer_size={args.shuffle_buffer_size}",
        f"--image_aug={args.image_aug}",
        f"--lora_rank={args.lora_rank}",
        f"--save_latest_checkpoint_only={args.save_latest_only}",
        f"--wandb_project={args.wandb_project}",
    ]
    if args.use_oft:
        # OpenVLA-OFT FinetuneConfig (openvla-oft/vla-scripts/finetune.py)
        torchrun_cmd += [
            f"--save_freq={args.save_steps}",
            f"--use_l1_regression={not args.use_diffusion}",
            f"--use_diffusion={args.use_diffusion}",
            f"--use_film={args.use_film}",
            f"--num_images_in_input={args.num_images_in_input}",
            f"--use_proprio={args.use_proprio}",
            f"--lr_warmup_steps={args.lr_warmup_steps}",
            f"--merge_lora_during_training={args.merge_lora_during_training}",
            f"--use_val_set={args.use_val_set}",
            f"--val_freq={args.val_freq}",
            f"--wandb_log_freq={args.wandb_log_freq}",
        ]
        if args.run_id_note:
            torchrun_cmd.append(f"--run_id_note={args.run_id_note}")
    else:
        # Original OpenVLA FinetuneConfig (openvla/vla-scripts/finetune.py)
        torchrun_cmd += [
            f"--adapter_tmp_dir={adapter_tmp_dir}",
            f"--save_steps={args.save_steps}",
            f"--use_lora={not args.no_lora}",
            f"--use_quantization={args.use_quantization}",
        ]
    if args.wandb_entity:
        torchrun_cmd.append(f"--wandb_entity={args.wandb_entity}")

    print("\n[3/3] Fine-tuning command:")
    print("  " + " \\\n    ".join(torchrun_cmd))

    if args.dry_run:
        print("\n[dry-run] Exiting without running the command.")
        return

    print(f"\nCheckpoints will be saved to: {run_root_dir}")
    if args.use_oft:
        print(
            "\nIMPORTANT: OpenVLA-OFT checkpoints contain lora_adapter/, action_head--*.pt"
            + (", proprio_projector--*.pt" if args.use_proprio else "")
            + ",\nand a merged model. Load them with the openvla-oft inference utilities and pass\n"
            f"--unnorm-key {unnorm_key}. Note: 5_control_robot_using_VLA.py currently targets the\n"
            "original OpenVLA inference API and needs updating before it can run OFT checkpoints.\n"
        )
    else:
        print(
            "\nIMPORTANT: After training, copy dataset_statistics.json from the checkpoint\n"
            f"directory next to your model weights and pass --unnorm-key {unnorm_key}\n"
            "when running 5_control_robot_using_VLA.py.\n"
        )

    # Create output directories so they exist before torchrun starts
    run_root_dir.mkdir(parents=True, exist_ok=True)
    if not args.use_oft:
        adapter_tmp_dir.mkdir(parents=True, exist_ok=True)

    # Launch – inherit the current environment so the active venv/conda is used
    env = os.environ.copy()
    # Ensure the selected backend's packages are importable when running finetune.py
    backend_root = str(paths["root"])
    python_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{backend_root}{os.pathsep}{python_path}" if python_path else backend_root
    
    # --- ADD/UPDATE THESE LINES ---
    env.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("WANDB_START_METHOD", "thread")
    # env.setdefault("WANDB_MODE", "disabled")  # uncomment to disable wandb
    env.setdefault("NCCL_IB_DISABLE", "1")
    # ------------------------------

    # openvla-oft has a non-functional placeholder default for wandb_entity, so W&B must
    # be disabled if no entity was provided (unlike openvla, which falls back to the
    # account's default entity).
    if args.use_oft and not args.wandb_entity:
        env.setdefault("WANDB_MODE", "disabled")
        print(
            "NOTE: --wandb-entity not provided – disabling W&B logging for this openvla-oft run "
            "(WANDB_MODE=disabled). Pass --wandb-entity to enable logging."
        )

    # Run from the backend's root directory. This is REQUIRED for openvla-oft:
    # its finetune.py syncs `./prismatic/{modeling,configuration}_prismatic.py`
    # (resolved relative to the CWD) into the checkpoint directory so that
    # trust_remote_code loads the OFT model classes (with e.g.
    # `set_num_images_in_input`) instead of the checkpoint's vanilla ones.
    result = subprocess.run(torchrun_cmd, env=env, cwd=str(paths["root"]))
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
