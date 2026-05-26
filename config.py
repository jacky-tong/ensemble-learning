import os

# ---- Paths ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_visdrone")
MODELS_DIR = os.path.join(BASE_DIR, "models_visdrone")
RESULTS_DIR = os.path.join(BASE_DIR, "results_visdrone")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
REPORT_DIR = os.path.join(BASE_DIR, "report")
PPT_DIR = os.path.join(BASE_DIR, "ppt")

for d in [DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR, REPORT_DIR, PPT_DIR]:
    os.makedirs(d, exist_ok=True)

# ---- Dataset (VisDrone) ----
DATASET_YAML = os.path.join(DATA_DIR, "visdrone.yaml")
NUM_CLASSES = 10
CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]

# ---- Training ----
MODEL_NAME = os.path.join(BASE_DIR, "yolov8n.pt")  # pretrained weights
IMG_SIZE = 640
BATCH_SIZE = 8
EPOCHS = 25
WORKERS = 4
DEVICE = 0

# ---- Multi-seed (2 seeds for time) ----
SEEDS = [0, 42]

# ---- K-Fold (3 folds for time) ----
K_FOLDS = 3

# ---- Bootstrap Bagging ----
BOOTSTRAP_RATIO = 0.7
BOOTSTRAP_RUNS = 2

# ---- Snapshot ----
SNAPSHOT_EPOCHS = [13, 19, 25]

# ---- WBF ----
WBF_IOU_THR = 0.55
WBF_SKIP_BOX_THR = 0.001

# ---- TTA ----
TTA_SCALES = [1.0, 1.5]
TTA_FLIP = True

# ---- Eval ----
CONF_THRES = 0.001
IOU_THRES = 0.6
