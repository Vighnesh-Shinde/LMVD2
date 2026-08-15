"""Central configuration: dataset paths, feature spec, and paper-stated claims.

Every number the paper asserts lives in PAPER_CLAIMS so the validation script can
diff it against what is actually on disk instead of us trusting the PDF.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
DATASET_ROOT = Path("/home/rit/Desktop/Capstone_G2/LMVD/LMVD_Feature")
AUDIO_DIR = DATASET_ROOT / "Audio_feature"          # VGGish .npy, (T, 128)
VIDEO_DIR = DATASET_ROOT / "Video_feature"          # raw OpenFace .csv, 470 cols
LABEL_DIR = Path("/home/rit/Desktop/Capstone_G2/LMVD/LMVD-main/label")

PROJECT_ROOT = Path("/home/rit/Desktop/Capstone_G2/LMVD2")
CACHE_DIR = PROJECT_ROOT / "cache"
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

# ---------------------------------------------------------------- sequence shapes
# MDDformer's own loader pads/truncates video to 915 steps and audio to 186.
# We keep the same budget so sequence length is not a confound in the comparison.
VISUAL_LEN = 915
AUDIO_LEN = 186
AUDIO_DIM = 128          # VGGish embedding width

# ---------------------------------------------------------------- OpenFace columns
# Selected by NAME, not by positional index. The authors' tcnfeature.py hard-codes
# integer slices, which silently breaks if OpenFace column order ever changes.

AU_R_COLS = [  # 17 continuous AU intensities (0-5). UNUSED by MDDformer.
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r", "AU09_r",
    "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r", "AU20_r", "AU23_r",
    "AU25_r", "AU26_r", "AU45_r",
]
AU_C_COLS = [  # 18 binary AU presence flags. MDDformer uses these (minus AU07).
    "AU01_c", "AU02_c", "AU04_c", "AU05_c", "AU06_c", "AU07_c", "AU09_c",
    "AU10_c", "AU12_c", "AU14_c", "AU15_c", "AU17_c", "AU20_c", "AU23_c",
    "AU25_c", "AU26_c", "AU28_c", "AU45_c",
]
LMK_X_COLS = [f"x_{i}" for i in range(68)]
LMK_Y_COLS = [f"y_{i}" for i in range(68)]
GAZE_COLS = [  # 6 real direction dims + 2 true gaze angles.
    # MDDformer takes only the first 6 and pads with 6 hard-coded ZEROS,
    # discarding gaze_angle_x/y entirely.
    "gaze_0_x", "gaze_0_y", "gaze_0_z",
    "gaze_1_x", "gaze_1_y", "gaze_1_z",
    "gaze_angle_x", "gaze_angle_y",
]
POSE_COLS = ["pose_Tx", "pose_Ty", "pose_Tz", "pose_Rx", "pose_Ry", "pose_Rz"]

META_COLS = ["frame", "timestamp", "confidence", "success"]

# Final per-frame visual vector layout (185 dims total).
FEATURE_BLOCKS = [
    ("au_r", len(AU_R_COLS)),      # 17
    ("au_c", len(AU_C_COLS)),      # 18
    ("landmarks", 136),            # 68 pts x 2, translation+scale normalised
    ("gaze", len(GAZE_COLS)),      # 8
    ("pose", len(POSE_COLS)),      # 6
]
VISUAL_DIM = sum(n for _, n in FEATURE_BLOCKS)  # 185

USECOLS = (META_COLS + GAZE_COLS + POSE_COLS + LMK_X_COLS + LMK_Y_COLS
           + AU_R_COLS + AU_C_COLS)

# Landmark indices used to define the inter-ocular normalisation distance.
LMK_EYE_OUTER_R, LMK_EYE_OUTER_L = 36, 45

# ---------------------------------------------------------------- paper claims
PAPER_CLAIMS = {
    "n_samples": 1823,
    "n_participants": 1475,
    "n_depressed": 908,
    "n_non_depressed": 915,
    "total_hours": 214,
    "au_dim": 17,
    "landmark_points": 68,
    "gaze_dim": 48,        # "four sets ... with 12 dimensions each"
    "pose_dim": 6,
    "audio_feature": "VGGish",
    "raw_audio_released": True,   # paper says yes; checked against disk
    "mddformer_accuracy": 76.88,
    "mddformer_f1": 76.85,
    "mddformer_precision": 77.02,
    "mddformer_recall": 76.88,
    "lmtformer_f1": 82.74,
}

SEED = 42
N_FOLDS = 10
