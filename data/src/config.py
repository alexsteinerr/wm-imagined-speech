from pathlib import Path
import numpy as np

CACHE = Path("cache")
CLIP = 10.0  # after z-scoring (Card is released clipped at 10)
K_MAD = 8.0  # in MADs, log domain

# Normalisation of the Kunz sentence files:
#   "block": per block and channel
#   "session": pooled over all sentence files of a day, so attempted and
#   imagined trials share the same statistics
NORM_SENTENCES = "block"

# Card has 512 features: 256 threshold crossings, then 256 spike band power.
# Each half is ordered ventral 6v, area 4, 55b, dorsal 6v (64 channels each).
CARD_SBP = slice(256, 512)
CARD_V = slice(0, 64)  # ventral 6v SBP
CARD_D = slice(192, 256)  # dorsal 6v SBP
CARD_TRANSFORM = ("asinh", -0.0570, 0.7456)  # estimated on a subsample of the Card train+val files

# Willett spikePow (T, 256), 0-indexed columns:
# ventral 6v = 0-31 and 96-127, dorsal 6v = 32-95
WILLETT_V = np.r_[0:32, 96:128]
WILLETT_D = np.arange(32, 96)

# Kunz array name -> region. 6d, PEF, M1 and 55b are not 6v.
VENTRAL = {"i6v", "ventral6v"}
DORSAL = {"s6v", "s6v-v", "s6v-d"}

WORDS = ["ban", "choice", "day", "feel", "kite", "though", "were"]
FINE2COARSE = {
    "attempted": "AS",
    "mouthed": "AS",
    "imagined1stMotor": "IS",
    "imagined1stAuditory": "IS",
    "imaginedListening": "IS",  # imagined speech, not passive listening
    "listening": "L",
    "reading": "SR",
}

PASSIVE_WINDOW = {"isolated": "delay_go"}
INTERLEAVED_L_WINDOW = {"T12": "delay_go", "T15": "go", "T16": "go", "T17": "go"}
