import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

N_VENTRAL_CHANNELS = 64
N_DORSAL_CHANNELS = 128

BEHAVIOURS = {"AS": 0, "IS": 1, "L": 2, "SR": 3}
PARTICIPANTS = {"T12": 0, "T15": 1, "T16": 2, "T17": 3}

# ARPAbet
PHONEMES = (
    "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH"
).split()

BLANK_ID = 0
SIL_ID = 40
PHONEME_TO_ID = {p: i + 1 for i, p in enumerate(PHONEMES)}

# stage-1 corpora as (behaviour, dataset) filters
PRETRAIN_SETS = {
    "P1": dict(behaviours={"IS"}, datasets={"kunz"}),
    "P2": dict(behaviours={"IS", "AS"}, datasets={"kunz", "willett", "card"}),
    "P3": dict(behaviours={"IS", "AS", "L", "SR"}, datasets={"kunz", "willett", "card"}),
    # P3 without imagined speech
    "P3noIS": dict(behaviours={"AS", "L", "SR"}, datasets={"kunz", "willett", "card"}),
}


def _read_meta(splits_csv: str) -> pd.DataFrame:
    """Read the splits CSV, keeping empty strings."""
    return pd.read_csv(splits_csv, keep_default_na=False)


def _read_session_map(splits_csv: str) -> dict:
    """Session -> int id, stored next to `splits_csv`."""
    with open(Path(splits_csv).parent / "session_map.json") as f:
        return json.load(f)


def _region_mask(meta: pd.DataFrame, regions: tuple[str, ...]) -> np.ndarray:
    """True where the trial has any of the regions ('v' / 'd')."""
    ok = np.zeros(len(meta), dtype=bool)
    if "v" in regions or "a" in regions:  # 'a' uses the same trials as the ventral runs
        ok |= meta.has_v.to_numpy(bool)
    if "d" in regions:
        ok |= meta.has_d.to_numpy(bool)
    return ok


@lru_cache(maxsize=1)
def _get_cmudict():
    try:
        import cmudict
    except ImportError as e:
        raise ImportError("cmudict is needed for CTC labels (pip install cmudict).") from e
    return cmudict.dict()


def text_to_ids(text: str, sil_between_words: bool = True) -> list[int] | None:
    """Phoneme ids 1..39 with SIL = 40 from CMUdict, or None if a word is OOV."""
    cmu = _get_cmudict()
    ids: list[int] = []
    for word in text.split():
        prons = cmu.get(word)
        if not prons:
            return None
        ids.extend(PHONEME_TO_ID[re.sub(r"\d", "", p)] for p in prons[0])
        if sil_between_words:
            ids.append(SIL_ID)
    if not sil_between_words:
        ids.append(SIL_ID)
    return ids
