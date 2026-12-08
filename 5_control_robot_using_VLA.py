"""Closed-loop OpenVLA control of a Franka arm via deoxys.

This script combines:
  * `openvla/vla-scripts/example_realsense.py` (RealSense capture + OpenVLA action prediction)
  * `deoxys_control/deoxys/examples/osc_control.py` (deoxys OSC_POSE Cartesian control)

into a single loop that repeatedly:
  1. takes a picture from an Intel RealSense camera,
  2. predicts a 7-DoF action with OpenVLA,
  3. moves the robot using that action (deoxys OSC_POSE controller),
  4. repeats until `--max-steps` is reached (or Ctrl-C).

OpenVLA action layout (un-normalized, single-step *relative* command):
    action[0:3] -> delta translation (dx, dy, dz) in meters
    action[3:6] -> delta rotation    (droll, dpitch, dyaw) in radians (xyz Euler)
    action[6]   -> gripper command   (~[0, 1]; for bridge_orig: 1 = open, 0 = close)

NOTE: openvla-7b + bridge_orig was trained on a WidowX/BridgeData V2 setup. Expect
to fine-tune and to verify frame/gripper conventions before trusting it on a Franka.

OpenVLA-OFT (--use-oft):
    Pass --use-oft to run a checkpoint fine-tuned with the openvla-oft pipeline
    (see 6_finetune_openvla.py --use-oft). The model then predicts a *chunk* of
    continuous actions per query, which is executed open-loop. Mirror the flags
    used during fine-tuning: --use-proprio, --use-film, --use-l1-regression /
    --use-diffusion, --num-images-in-input, --center-crop, --lora-rank.
"""

# === faulthandler: print Python traceback on SIGSEGV ===
import faulthandler, sys
faulthandler.enable(file=sys.stderr)

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

# When --use-oft is given, the openvla-oft/ codebase must shadow any installed
# `prismatic` / `experiments` packages *before* either is imported below, since
# both openvla/ and openvla-oft/ ship a `prismatic` package but only the OFT one
# supports action chunking, continuous action heads, proprio, and FiLM.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_USE_OFT = "--use-oft" in sys.argv
if _USE_OFT:
    sys.path.insert(0, os.path.join(_SCRIPT_DIR, "openvla-oft"))

try:
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
except Exception as e:
    pass


# triton/knobs.py segfaults on this system (Python 3.12 + CUDA incompatibility).
# Setting sys.modules['triton'] = None makes Python raise ImportError on any
# `import triton`, so torch._dynamo.utils.has_triton_package() returns False
# instead of crashing.
# sys.modules.setdefault("triton", None)


import argparse
import json
import threading
import time

import numpy as np
import cv2
import pyrealsense2 as rs
import torch
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation as R
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

try:
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    _PRISMATIC_AVAILABLE = True
except Exception as e:
    _PRISMATIC_AVAILABLE = False

from deoxys import config_root
from deoxys.experimental.motion_utils import reset_joints_to
from deoxys.franka_interface import FrankaInterface
from deoxys.utils import transform_utils
from deoxys.utils.config_utils import get_default_controller_config
from deoxys.utils.log_utils import get_deoxys_example_logger

logger = get_deoxys_example_logger()

# For bridge_orig, gripper value is ~[0, 1] with 1 = open, 0 = close.
GRIPPER_OPEN_THRESHOLD = 0.5
# deoxys OSC gripper command convention: -1.0 opens, 1.0 closes.
GRIPPER_OPEN_CMD = -1.0
GRIPPER_CLOSE_CMD = 1.0
# Franka Panda hand max opening width (meters); matches 3_convert_data_to_rlds.py,
# used to normalize the gripper dimension of the OFT proprio state.
GRIPPER_MAX_WIDTH = 0.08

# A reasonable "home" configuration to start every episode from.
RESET_JOINT_POSITIONS = [
    0.09162008114028396,
    -0.19826458111314524,
    -0.01990020486871322,
    -2.4732269941140346,
    -0.01307073642274261,
    2.30396583422025,
    0.8480939705504309,
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    # Robot / controller.
    parser.add_argument("--interface-cfg", type=str, default="charmander.yml")
    parser.add_argument("--controller-type", type=str, default="OSC_POSE")
    parser.add_argument(
        "--steps-per-action",
        type=int,
        default=4,
        help="Number of deoxys control cycles used to realize a single VLA action "
        "(default: 4, i.e. ~0.2 s at the 20 Hz deoxys policy rate, matching the "
        "5 Hz action rate of datasets built with 3_convert_data_to_rlds.py).",
    )
    parser.add_argument(
        "--max-pos-delta",
        type=float,
        default=0.05,
        help="Per-step translation clip (meters) applied to each VLA action.",
    )
    parser.add_argument(
        "--max-rot-delta",
        type=float,
        default=0.2,
        help="Per-step rotation clip (radians) applied to each VLA action.",
    )
    # VLA / camera.
    parser.add_argument("--model", type=str, default="openvla/openvla-7b")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--unnorm-key", type=str, default="bridge_orig")
    parser.add_argument("--instruction", type=str, default="grasp the red block")
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--control-hz", type=float, default=5.0)
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=360)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument(
        "--camera-config",
        type=str,
        default="config/camera.yaml",
        help="Recording camera config providing robot_cam_serial_numbers "
        "(cam_0 = primary, cam_1 = wrist), so inference uses the same physical "
        "cameras as data recording. Default: config/camera.yaml.",
    )
    parser.add_argument(
        "--camera-serial",
        type=str,
        default=None,
        help="Serial number of the primary camera (overrides cam_0 from --camera-config).",
    )
    parser.add_argument(
        "--wrist-camera-serial",
        type=str,
        default=None,
        help="Serial number of the wrist camera (overrides cam_1 from --camera-config).",
    )
    parser.add_argument(
        "--train-image-size",
        type=int,
        default=None,
        help="If set, squash each camera frame to this square resolution (INTER_AREA) "
        "to match the training RLDS dataset (see 3_convert_data_to_rlds.py, e.g. 256). "
        "If omitted, the raw camera frame is fed to the VLA processor unchanged.",
    )
    parser.add_argument(
        "--save-debug-images",
        action="store_true",
        help="Save the image fed to the VLA at each step for debugging.",
    )
    parser.add_argument(
        "--debug-image-dir",
        type=str,
        default="logs/debug_images",
        help="Directory to save per-step debug images (used with --save-debug-images).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable the live camera feed window.",
    )
    # OpenVLA-OFT (mirror the flags used during fine-tuning, see 6_finetune_openvla.py).
    parser.add_argument(
        "--use-oft",
        action="store_true",
        help="Run an OpenVLA-OFT checkpoint (openvla-oft/ codebase): continuous action "
        "head + action chunking, executed open-loop.",
    )
    parser.add_argument(
        "--use-proprio",
        action="store_true",
        help="[OFT] Model was fine-tuned with proprioceptive state input.",
    )
    parser.add_argument(
        "--use-film",
        action="store_true",
        help="[OFT] Model was fine-tuned with FiLM language-vision conditioning.",
    )
    parser.add_argument(
        "--use-l1-regression",
        action="store_true",
        help="[OFT] Use the L1 regression action head. If neither this nor "
        "--use-diffusion is given with --use-oft, L1 regression is assumed (OFT default).",
    )
    parser.add_argument(
        "--use-diffusion",
        action="store_true",
        help="[OFT] Use the diffusion action head instead of L1 regression.",
    )
    parser.add_argument(
        "--center-crop",
        action="store_true",
        help="[OFT] Center-crop input images (use if fine-tuned with random-crop image aug).",
    )
    parser.add_argument(
        "--num-images-in-input",
        type=int,
        default=1,
        help="[OFT] Number of camera images per step (1 = primary only, 2 = + wrist). "
        "With 2, the wrist camera (cam_1 in --camera-config) is opened and fed to "
        "the model as 'wrist_image', matching datasets built with "
        "3_convert_data_to_rlds.py --wrist-cam-index. Default: 1.",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=32,
        help="[OFT] LoRA rank used during fine-tuning (only needed with --use-film). Default: 32.",
    )
    parser.add_argument(
        "--num-diffusion-steps-train",
        type=int,
        default=50,
        help="[OFT] Diffusion steps used during training (with --use-diffusion). Default: 50.",
    )
    parser.add_argument(
        "--num-diffusion-steps-inference",
        type=int,
        default=50,
        help="[OFT] Diffusion steps used at inference (with --use-diffusion). Default: 50.",
    )
    parser.add_argument(
        "--num-open-loop-steps",
        type=int,
        default=None,
        help="[OFT] Number of actions from each predicted chunk to execute open-loop "
        "before re-querying the policy. Default: the full chunk (NUM_ACTIONS_CHUNK).",
    )
    args = parser.parse_args()
    if args.num_images_in_input > 1 and not args.use_oft:
        parser.error(
            "--num-images-in-input > 1 requires --use-oft: the base OpenVLA model "
            "only supports a single camera image."
        )
    if args.num_images_in_input > 2:
        parser.error(
            "--num-images-in-input > 2 is not supported: this setup has one primary "
            "and one wrist camera (see config/camera.yaml)."
        )
    return args


# ---------------------------------------------------------------------------
# RealSense camera (kept open across the loop for efficiency)
# ---------------------------------------------------------------------------
class RealSenseCamera:
    """Persistent Intel RealSense color stream returning PIL images.

    A background thread continuously drains the pipeline (so frames are never
    stale) and optionally shows a live feed window with `overlay_text` drawn
    on it. All OpenCV GUI calls are confined to that single thread.

    `serial_number` binds the instance to a specific device (matching the
    recording setup in openteach, which selects cameras by serial). When a
    `wrist_camera` (another RealSenseCamera with show_feed=False) is given,
    its latest frame is shown side-by-side in the live feed window.
    """

    WINDOW_NAME = "VLA camera feed"
    OVERLAY_FONT = cv2.FONT_HERSHEY_SIMPLEX
    OVERLAY_FONT_SCALE = 0.6
    OVERLAY_MARGIN = 10
    OVERLAY_LINE_HEIGHT = 25

    def __init__(
        self,
        width=640,
        height=360,
        fps=30,
        warmup_frames=30,
        resize_size=None,
        show_feed=True,
        overlay_text=None,
        serial_number=None,
        wrist_camera=None,
    ):
        self.resize_size = resize_size
        self.show_feed = show_feed
        self.overlay_text = overlay_text
        self.wrist_camera = wrist_camera
        self._overlay_lines = None  # wrapped lines cache, keyed by frame width
        self._overlay_lines_width = None
        self.pipeline = rs.pipeline()
        config = rs.config()
        if serial_number is not None:
            config.enable_device(str(serial_number))
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        self.pipeline.start(config)
        # Discard initial frames so auto-exposure / white-balance can settle.
        for _ in range(warmup_frames):
            self.pipeline.wait_for_frames()

        self._lock = threading.Lock()
        self._latest_frame = None
        self._running = True
        self._quit_requested = False
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        # Block until the first frame has been captured.
        while True:
            with self._lock:
                if self._latest_frame is not None:
                    break
            time.sleep(0.01)

    def _capture_loop(self):
        """Continuously grab frames; keep the latest and show the live feed."""
        while self._running:
            frames = self.pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            color_image = np.asanyarray(color_frame.get_data())  # RGB
            with self._lock:
                self._latest_frame = color_image
            if self.show_feed:
                display = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)
                if self.wrist_camera is not None:
                    wrist_frame = self.wrist_camera.latest_frame
                    if wrist_frame is not None:
                        wrist_display = cv2.cvtColor(wrist_frame, cv2.COLOR_RGB2BGR)
                        if wrist_display.shape[0] != display.shape[0]:
                            scale = display.shape[0] / wrist_display.shape[0]
                            wrist_display = cv2.resize(
                                wrist_display,
                                (int(round(wrist_display.shape[1] * scale)), display.shape[0]),
                            )
                        display = np.hstack([display, wrist_display])
                if self.overlay_text:
                    y = self.OVERLAY_LINE_HEIGHT
                    for line in self._wrap_overlay_text(display.shape[1]):
                        # Black outline + white text for readability.
                        cv2.putText(display, line, (self.OVERLAY_MARGIN, y), self.OVERLAY_FONT,
                                    self.OVERLAY_FONT_SCALE, (0, 0, 0), 3, cv2.LINE_AA)
                        cv2.putText(display, line, (self.OVERLAY_MARGIN, y), self.OVERLAY_FONT,
                                    self.OVERLAY_FONT_SCALE, (255, 255, 255), 1, cv2.LINE_AA)
                        y += self.OVERLAY_LINE_HEIGHT
                cv2.imshow(self.WINDOW_NAME, display)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    self._quit_requested = True
        if self.show_feed:
            cv2.destroyWindow(self.WINDOW_NAME)

    def _wrap_overlay_text(self, frame_width):
        """Word-wrap `overlay_text` so every line fits within the frame width.

        The wrapped lines are cached and only recomputed if the frame width changes.
        Words that are themselves wider than the frame are broken across lines.
        """
        if self._overlay_lines is not None and self._overlay_lines_width == frame_width:
            return self._overlay_lines

        max_width = max(frame_width - 2 * self.OVERLAY_MARGIN, 1)

        def text_width(s):
            return cv2.getTextSize(s, self.OVERLAY_FONT, self.OVERLAY_FONT_SCALE, 3)[0][0]

        lines = []
        for paragraph in self.overlay_text.split("\n"):
            current = ""
            for word in paragraph.split(" "):
                candidate = f"{current} {word}" if current else word
                if text_width(candidate) <= max_width:
                    current = candidate
                    continue
                if current:
                    lines.append(current)
                    current = ""
                # Break words that are too wide for a single line by character.
                while text_width(word) > max_width and len(word) > 1:
                    cut = len(word)
                    while cut > 1 and text_width(word[:cut]) > max_width:
                        cut -= 1
                    lines.append(word[:cut])
                    word = word[cut:]
                current = word
            lines.append(current)

        self._overlay_lines = lines
        self._overlay_lines_width = frame_width
        return lines

    @property
    def latest_frame(self):
        """Latest raw RGB frame (copy), or None if none captured yet."""
        with self._lock:
            return None if self._latest_frame is None else self._latest_frame.copy()

    def get_image(self) -> Image.Image:
        with self._lock:
            color_image = self._latest_frame.copy()
        # Optionally squash to the training resolution (INTER_AREA), mirroring the
        # RLDS conversion in 3_convert_data_to_rlds.py so the model sees
        # in-distribution inputs. Frames are already RGB (rs.format.rgb8), so no
        # BGR flip is needed. When resize_size is None the raw frame is returned.
        if self.resize_size is not None:
            color_image = cv2.resize(
                color_image,
                (self.resize_size, self.resize_size),
                interpolation=cv2.INTER_AREA,
            )
        return Image.fromarray(color_image)

    def close(self):
        self._running = False
        self._thread.join(timeout=2.0)
        self.pipeline.stop()

    @property
    def quit_requested(self) -> bool:
        """True once the user has pressed 'q' in the live feed window."""
        return self._quit_requested


# ---------------------------------------------------------------------------
# OpenVLA
# ---------------------------------------------------------------------------
def load_vla(model_name: str, device: str):
    """Load the OpenVLA processor and model onto the requested device."""
    # Register Prismatic AutoClasses for local checkpoints so weights are loaded
    # with the correct local class implementations (mirrors openvla_utils.py).
    if os.path.isdir(model_name) and _PRISMATIC_AVAILABLE:
        AutoConfig.register("openvla", OpenVLAConfig)
        AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
        AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
        AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
        logger.info("Registered local Prismatic AutoClasses for OpenVLA.")
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    # Use FlashAttention-2 when available: it substantially reduces per-step
    # inference latency for the 7B model. Fall back to default attention if
    # flash_attn is missing or broken (e.g. triton stubbed out above).
    model_kwargs = {}
    try:
        import flash_attn  # noqa: F401

        model_kwargs["attn_implementation"] = "flash_attention_2"
        logger.info("flash_attn detected -> loading with flash_attention_2.")
    except Exception:
        logger.warning(
            "flash_attn not available -> using default attention. "
            "Install `flash-attn` for significantly faster inference."
        )
    vla = AutoModelForVision2Seq.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map={"": device},
        **model_kwargs,
    )
    # Load dataset statistics for fine-tuned models (needed for action un-normalization).
    stats_path = os.path.join(model_name, "dataset_statistics.json")
    if os.path.isfile(stats_path):
        with open(stats_path, "r") as f:
            vla.norm_stats = json.load(f)
    elif os.path.isdir(model_name):
        # A local fine-tuned checkpoint without its stats file would silently
        # un-normalize with the base model's stats (e.g. bridge_orig) -> wrong actions.
        raise FileNotFoundError(
            f"'{stats_path}' not found. A fine-tuned checkpoint must include the "
            "dataset_statistics.json saved during training, otherwise actions are "
            "un-normalized with the base model's statistics. Copy it from the "
            "fine-tuning run directory into the checkpoint directory."
        )
    return processor, vla


def load_vla_oft(args):
    """Load an OpenVLA-OFT checkpoint plus its extra component checkpoints.

    Uses the loading utilities from openvla-oft/experiments/robot/openvla_utils.py
    (action head, optional proprio projector / noisy action projector / FiLM).
    Returns (cfg, processor, vla, action_head, proprio_projector, noisy_action_projector).
    """
    from types import SimpleNamespace

    from experiments.robot.openvla_utils import (
        get_action_head,
        get_noisy_action_projector,
        get_processor,
        get_proprio_projector,
        get_vla,
    )
    from prismatic.vla.constants import (
        ACTION_PROPRIO_NORMALIZATION_TYPE,
        NUM_ACTIONS_CHUNK,
        PROPRIO_DIM,
        ROBOT_PLATFORM,
    )

    # openvla-oft selects these constants by substring-matching sys.argv at import
    # time (see openvla-oft/prismatic/vla/constants.py). Fine-tuning in this repo
    # uses the LIBERO fallback (BOUNDS_Q99, chunk=8, proprio_dim=8); if the
    # inference command line contains "aloha"/"bridge", actions would be
    # un-normalized with the wrong scheme. Verify with
    # check_train_inference_consistency.py.
    logger.info(
        f"OFT constants (selected from sys.argv, platform={ROBOT_PLATFORM}): "
        f"NUM_ACTIONS_CHUNK={NUM_ACTIONS_CHUNK}, PROPRIO_DIM={PROPRIO_DIM}, "
        f"normalization={ACTION_PROPRIO_NORMALIZATION_TYPE.value}"
    )
    if ROBOT_PLATFORM != "LIBERO":
        logger.warning(
            f"OFT platform '{ROBOT_PLATFORM}' detected from the command line, but "
            "fine-tuning with 6_finetune_openvla.py uses the LIBERO fallback "
            "constants. Un-normalization will NOT match training! Remove "
            "'aloha'/'bridge' substrings from the command line."
        )

    if not (args.use_l1_regression or args.use_diffusion):
        logger.info("--use-oft given without --use-l1-regression/--use-diffusion; "
                    "assuming L1 regression head (OFT default).")
        args.use_l1_regression = True

    cfg = SimpleNamespace(
        pretrained_checkpoint=os.path.abspath(args.model),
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

    # get_vla() syncs modeling_prismatic.py / configuration_prismatic.py into the
    # checkpoint by walking "./prismatic/" relative to the CWD, so it must run
    # from inside openvla-oft/ (where that package lives) to find them.
    cwd = os.getcwd()
    os.chdir(os.path.join(_SCRIPT_DIR, "openvla-oft"))
    try:
        vla = get_vla(cfg)
    finally:
        os.chdir(cwd)
    processor = get_processor(cfg)
    action_head = get_action_head(cfg, llm_dim=vla.llm_dim)
    proprio_projector = (
        get_proprio_projector(cfg, llm_dim=vla.llm_dim, proprio_dim=PROPRIO_DIM)
        if args.use_proprio
        else None
    )
    noisy_action_projector = (
        get_noisy_action_projector(cfg, llm_dim=vla.llm_dim) if args.use_diffusion else None
    )
    logger.info(f"OFT model loaded (NUM_ACTIONS_CHUNK={NUM_ACTIONS_CHUNK}).")
    return cfg, processor, vla, action_head, proprio_projector, noisy_action_projector


def get_proprio_state(robot_interface) -> np.ndarray:
    """Build the 8-dim proprio state [xyz, euler_xyz, pad, gripper_norm].

    Matches the RLDS `state` layout produced by 3_convert_data_to_rlds.py.
    """
    ee_pose = robot_interface.last_eef_pose
    pos = ee_pose[:3, 3]
    euler = R.from_matrix(ee_pose[:3, :3]).as_euler("xyz")
    gripper_width = float(np.asarray(robot_interface.last_gripper_q).flatten()[0])
    gripper_norm = np.clip(gripper_width / GRIPPER_MAX_WIDTH, 0.0, 1.0)
    return np.concatenate([pos, euler, [0.0], [gripper_norm]]).astype(np.float64)


def predict_action_chunk_oft(
    cfg, vla, processor, action_head, proprio_projector, noisy_action_projector,
    image, instruction, proprio_state=None, wrist_image=None,
):
    """Run the OFT VLA and return the predicted chunk as a list of 7-DoF actions."""
    from experiments.robot.openvla_utils import get_vla_action

    obs = {"full_image": np.asarray(image, dtype=np.uint8)}
    if wrist_image is not None:
        obs["wrist_image"] = np.asarray(wrist_image, dtype=np.uint8)
    if cfg.use_proprio:
        obs["state"] = proprio_state
    t0 = time.time()
    actions = get_vla_action(
        cfg,
        vla,
        processor,
        obs,
        instruction,
        action_head=action_head,
        proprio_projector=proprio_projector,
        noisy_action_projector=noisy_action_projector,
        use_film=cfg.use_film,
    )
    t1 = time.time()
    logger.info(f"VLA inference time: {t1 - t0:.4f} seconds (chunk of {len(actions)})")
    return [np.asarray(a, dtype=np.float64) for a in actions]


def load_camera_serials(camera_config_path):
    """Read `robot_cam_serial_numbers` from the recording camera config.

    Returns a (possibly empty) list of serial strings ordered as during data
    recording: cam_0 = primary/static camera, cam_1 = wrist camera.
    """
    try:
        with open(camera_config_path, "r") as f:
            cam_cfg = yaml.safe_load(f)
        return [str(s) for s in cam_cfg.get("robot_cam_serial_numbers", [])]
    except Exception as e:
        logger.warning(f"Could not read camera config '{camera_config_path}': {e}")
        return []


def build_prompt(instruction: str) -> str:
    """Wrap the raw instruction in the prompt template used during (fine-)tuning."""
    return f"In: What action should the robot take to {instruction.lower()}?\nOut:"


def predict_action(processor, vla, image, prompt, unnorm_key, device):
    """Run the VLA and return the predicted 7-DoF action (numpy array)."""
    inputs = processor(prompt, image).to(device, dtype=torch.bfloat16)
    t0 = time.time()
    action = vla.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False)
    t1 = time.time()
    logger.info(f"VLA inference time: {t1 - t0:.4f} seconds")
    return np.asarray(action, dtype=np.float64)


def split_action(action):
    """Split a 7-DoF action into (delta_pos[3], delta_euler[3], gripper_scalar)."""
    action = np.asarray(action, dtype=np.float64)
    return action[0:3], action[3:6], float(action[6])


# ---------------------------------------------------------------------------
# deoxys OSC_POSE control
# ---------------------------------------------------------------------------
def osc_move(robot_interface, controller_type, controller_cfg, target_pose, gripper_cmd, num_steps):
    """Drive the end-effector toward `target_pose` using clipped OSC deltas.

    Mirrors `examples/osc_control.py::osc_move`, but the gripper command is
    parameterized instead of hard-coded.
    """
    target_pos, target_quat = target_pose
    target_pos = np.asarray(target_pos, dtype=np.float64).flatten()

    action = None
    for _ in range(num_steps):
        current_pose = robot_interface.last_eef_pose
        current_pos = current_pose[:3, 3]
        current_rot = current_pose[:3, :3]
        current_quat = transform_utils.mat2quat(current_rot)
        if np.dot(target_quat, current_quat) < 0.0:
            current_quat = -current_quat
        quat_diff = transform_utils.quat_distance(target_quat, current_quat)
        axis_angle_diff = transform_utils.quat2axisangle(quat_diff)

        action_pos = np.clip((target_pos - current_pos) * 10, -1.0, 1.0)
        action_axis_angle = np.clip(axis_angle_diff.flatten() * 1, -0.5, 0.5)

        action = action_pos.tolist() + action_axis_angle.tolist() + [gripper_cmd]
        robot_interface.control(
            controller_type=controller_type,
            action=action,
            controller_cfg=controller_cfg,
        )
    return action


def apply_vla_action(
    robot_interface,
    controller_type,
    controller_cfg,
    action,
    num_steps,
    max_pos_delta,
    max_rot_delta,
):
    """Interpret a 7-DoF OpenVLA action and execute it on the robot.

    The translation/rotation deltas are applied in the end-effector (body) frame,
    integrated onto the current measured pose to form a Cartesian target, which is
    then reached via `osc_move`.
    """
    delta_pos, delta_euler, gripper = split_action(action)

    # Safety: clip per-step deltas against erratic predictions.
    delta_pos = np.clip(delta_pos, -max_pos_delta, max_pos_delta)
    delta_euler = np.clip(delta_euler, -max_rot_delta, max_rot_delta)

    current_pose = robot_interface.last_eef_pose
    current_pos = current_pose[:3, 3]
    current_rot = current_pose[:3, :3]

    target_pos = current_pos + delta_pos
    # Right-multiply to apply the rotation delta in the end-effector (body) frame.
    delta_rot = R.from_euler("xyz", delta_euler).as_matrix()
    target_rot = current_rot @ delta_rot
    target_quat = transform_utils.mat2quat(target_rot)

    gripper_cmd = GRIPPER_OPEN_CMD if gripper > GRIPPER_OPEN_THRESHOLD else GRIPPER_CLOSE_CMD

    osc_move(
        robot_interface,
        controller_type,
        controller_cfg,
        (target_pos, target_quat),
        gripper_cmd,
        num_steps,
    )


def wait_for_state(robot_interface):
    """Block until the robot has streamed at least one state message."""
    while robot_interface.state_buffer_size == 0:
        logger.warning("Robot state not received yet...")
        time.sleep(0.5)


# ---------------------------------------------------------------------------
# Main closed loop
# ---------------------------------------------------------------------------
def main():
    args = parse_args()

    # Pre-initialize the PyTorch CUDA context *before* deoxys/ZMQ native
    # libraries start background threads.  Without this, CUDA init that
    # happens inside from_pretrained() races with already-running C threads
    # and causes a SIGSEGV (exit 139).
    if args.device.startswith("cuda"):
        logger.info(f"Warming up CUDA context on {args.device}...")
        _t = torch.zeros(1, device=args.device)
        torch.cuda.synchronize(args.device)
        del _t

    # --- Robot ---
    robot_interface = FrankaInterface(
        config_root + f"/{args.interface_cfg}", use_visualizer=False
    )
    controller_type = args.controller_type
    controller_cfg = get_default_controller_config(controller_type)

    wait_for_state(robot_interface)
    logger.info("Resetting to home joint configuration...")
    reset_joints_to(robot_interface, RESET_JOINT_POSITIONS, timeout=20)

    # --- VLA + camera ---
    logger.info(f"Loading OpenVLA model '{args.model}'...")
    if args.use_oft:
        if args.device != "cuda:0":
            logger.warning(
                "openvla-oft's utilities always use cuda:0; ignoring --device "
                f"'{args.device}' for the OFT model components."
            )
        cfg_oft, processor, vla, action_head, proprio_projector, noisy_action_projector = (
            load_vla_oft(args)
        )
    else:
        processor, vla = load_vla(args.model, args.device)
        cfg_oft = action_head = proprio_projector = noisy_action_projector = None
    assert args.unnorm_key in vla.norm_stats, (
        f"--unnorm-key '{args.unnorm_key}' not found in model norm_stats. "
        f"Available keys: {list(vla.norm_stats.keys())}"
    )
    prompt = build_prompt(args.instruction)
    logger.info(f"Prompt: {prompt!r}")

    # --- Cameras (serials match the recording setup, see config/camera.yaml) ---
    use_wrist_camera = args.use_oft and args.num_images_in_input >= 2
    serials = load_camera_serials(args.camera_config)
    primary_serial = args.camera_serial or (serials[0] if serials else None)
    wrist_serial = args.wrist_camera_serial or (serials[1] if len(serials) > 1 else None)
    if primary_serial is None:
        logger.warning(
            "No primary camera serial found; using the first available device. "
            "This may not be the camera used during data recording!"
        )
    if use_wrist_camera and wrist_serial is None:
        raise RuntimeError(
            "--num-images-in-input 2 requires a wrist camera serial, but none was "
            f"found in '{args.camera_config}' (robot_cam_serial_numbers[1]) and "
            "--wrist-camera-serial was not given."
        )

    wrist_camera = None
    if use_wrist_camera:
        logger.info(f"Opening wrist camera (serial {wrist_serial})...")
        wrist_camera = RealSenseCamera(
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
            resize_size=args.train_image_size,
            show_feed=False,
            serial_number=wrist_serial,
        )

    logger.info(f"Opening primary camera (serial {primary_serial or 'auto'})...")
    camera = RealSenseCamera(
        width=args.camera_width,
        height=args.camera_height,
        fps=args.camera_fps,
        resize_size=args.train_image_size,
        show_feed=not args.no_display,
        overlay_text=prompt,
        serial_number=primary_serial,
        wrist_camera=wrist_camera,
    )

    if args.save_debug_images:
        os.makedirs(args.debug_image_dir, exist_ok=True)
        logger.info(f"Debug images will be saved to '{args.debug_image_dir}/'")

    period = 1.0 / args.control_hz if args.control_hz > 0 else 0.0

    try:
        for step in range(args.max_steps):
            loop_start = time.time()

            # Stop if the user pressed 'q' in the live feed window.
            if camera.quit_requested:
                logger.info("'q' pressed; stopping.")
                break

            # 1. Take a picture (the capture thread keeps the latest frame fresh).
            image = camera.get_image()
            wrist_image = wrist_camera.get_image() if wrist_camera is not None else None
            if args.save_debug_images:
                debug_path = os.path.join(args.debug_image_dir, f"step_{step:03d}.jpg")
                image.save(debug_path)
                if wrist_image is not None:
                    wrist_image.save(
                        os.path.join(args.debug_image_dir, f"step_{step:03d}_wrist.jpg")
                    )

            # 2. Generate action(s) with OpenVLA, then 3. move the robot.
            if args.use_oft:
                proprio_state = (
                    get_proprio_state(robot_interface) if args.use_proprio else None
                )
                actions = predict_action_chunk_oft(
                    cfg_oft, vla, processor, action_head, proprio_projector,
                    noisy_action_projector, image, args.instruction, proprio_state,
                    wrist_image=wrist_image,
                )
                if args.num_open_loop_steps is not None:
                    actions = actions[: args.num_open_loop_steps]
                for i, action in enumerate(actions):
                    if camera.quit_requested:
                        break
                    logger.info(
                        f"[step {step:03d}.{i:02d}] action="
                        f"{np.array2string(action, precision=3, suppress_small=True)}"
                    )
                    apply_vla_action(
                        robot_interface,
                        controller_type,
                        controller_cfg,
                        action,
                        num_steps=args.steps_per_action,
                        max_pos_delta=args.max_pos_delta,
                        max_rot_delta=args.max_rot_delta,
                    )
            else:
                action = predict_action(
                    processor, vla, image, prompt, args.unnorm_key, args.device
                )
                logger.info(
                    f"[step {step:03d}] action="
                    f"{np.array2string(action, precision=3, suppress_small=True)}"
                )
                apply_vla_action(
                    robot_interface,
                    controller_type,
                    controller_cfg,
                    action,
                    num_steps=args.steps_per_action,
                    max_pos_delta=args.max_pos_delta,
                    max_rot_delta=args.max_rot_delta,
                )

            # Maintain a roughly fixed control rate.
            elapsed = time.time() - loop_start
            if period and elapsed < period:
                time.sleep(period - elapsed)
    except KeyboardInterrupt:
        logger.info("Interrupted by user; stopping.")
    finally:
        camera.close()
        if wrist_camera is not None:
            wrist_camera.close()
        robot_interface.close()


if __name__ == "__main__":
    main()
