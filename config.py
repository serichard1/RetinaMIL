"""GENERAL CONFIGURATION OF RETINAMIL
All tunable hyperparameters can be changed from here.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

###############################
### Models

# MODEL = "retinamil"
MODEL = "shared_retinamil"

# folder containing the pretrained model .pt(h)
WEIGHTS_DIR = ROOT / "weights"

# "cuda", "cpu", or None = the GPU if there is one
DEVICE = None                    

###############################
### Zooming and selection

# Number of patches kept out of the level 1 (3x3=9 patches of the low resolution level)
CFP_K_LOW = 3
# Number of patches kept out of the level 2 (4 x CFP_K_LOW patches of the medium resolution level)
CFP_K_MID = 8
# Same for OCT
OCT_DRUSEN_K = 10
OCT_AMD_K = 8
# possibility to modify Shared RetinaMIL OCT k sample, independently from the RetinaMIL ones
SHARED_OCT_K = 8

###############################
### Output

# When the prediction falls in that range above or below the decision threshold, 
# the output becomes "uncertain" instead of stating positive/negative.
UNCERTAIN_MARGIN = 0.05

# Path to the (optional) desired, adjusted thresholds for each clinical sign (one file per model)
if MODEL == "shared_retinamil":
    THRESHOLDS_FILE = ROOT / "application" / "thresholds_shared.csv"
else:
    THRESHOLDS_FILE = ROOT / "application" / "thresholds.csv"

###############################
### Test-time augmentations

# number of repetitions. We display the original result (without TTA) as soon as it is available,
# then the prediction is refined;
# so using TTA_ROUNDS > 1 does not really impact user experience
TTA_ROUNDS = 20
TTA_SEED = 77

# if "out of memory" error, lower this number.
TTA_BATCH_SIZE = 4




