import math
import numpy as np
import pandas as pd
from collections import defaultdict

def open_set_split(
    df: pd.DataFrame,
    target_train_frac=0.80,
    target_test_known_frac=0.15,
    target_test_unknown_id_frac=0.05,   # fraction of IDENTITIES set aside as unseen
    min_images_per_id_for_known_test=2, # need ≥2 images to contribute to test_known
    random_state=42,
    id_col="id",
    identity_col="identity",
):
    """
    Returns a copy of df with a 'split' column in {'train', 'test'}, and 'open_state' column with values in {'known', 'unknown'}.
    Targets are approximate but enforced with sensible constraints to avoid leakage.
    """

    rng = np.random.default_rng(random_state)
    df = df.copy()

    # --- 1) Choose UNSEEN identities (open set) ---------------------------
    identities = df[identity_col].astype(str).unique()
    n_ids = len(identities)
    n_unseen_ids = max(1, math.floor(target_test_unknown_id_frac * n_ids))
    unseen_ids = set(rng.choice(identities, size=n_unseen_ids, replace=False))

    mask_unseen = df[identity_col].astype(str).isin(unseen_ids)
    test_unknown = df[mask_unseen]
    known = df[~mask_unseen]

    # --- 2) Compute target size for test_known (by IMAGES) ----------------
    n_total = len(df)
    target_test_known_images = math.floor(target_test_known_frac * n_total)

    # --- 3) From KNOWN identities, take a per-identity holdout ------------
    # Only identities with ≥ min_images_per_id_for_known_test can contribute to test_known
    test_known_indices = []
    train_indices = []

    # Compute proportional holdout p across KNOWN images
    n_known_images = len(known)
    p = 0.0 if n_known_images == 0 else target_test_known_images / n_known_images

    for ident, grp in known.groupby(identity_col):
        idx = grp.index.values
        n = len(idx)

        if n >= min_images_per_id_for_known_test:
            k = int(round(p * n))
            # require at least 1 for test and 1 for train if possible
            k = max(1, min(k, n - 1))
            chosen = rng.choice(idx, size=k, replace=False)
            test_known_indices.extend(chosen.tolist())
            remain = np.setdiff1d(idx, chosen, assume_unique=False)
            train_indices.extend(remain.tolist())
        else:
            # too small: keep all in train to avoid identities disappearing from train
            train_indices.extend(idx.tolist())

    # --- 4) If we overshoot/undershoot test_known target, adjust -----------
    current = len(test_known_indices)
    if current > target_test_known_images:
        # trim some test_known back to train (randomly)
        excess = current - target_test_known_images
        to_move = rng.choice(test_known_indices, size=excess, replace=False).tolist()
        test_known_set = set(test_known_indices)
        train_indices.extend(to_move)
        test_known_indices = [i for i in test_known_indices if i not in to_move]
    elif current < target_test_known_images:
        # try to move some train (from eligible identities with ≥2 images total) into test_known
        deficit = target_test_known_images - current
        # Only take from identities where moving 1 still leaves at least 1 in train
        train_df = known.loc[train_indices]
        # group by id; pick one per identity where count_in_train > 1?
        counts = train_df.groupby(identity_col)[id_col].count()
        eligible_idents = set(counts[counts > 1].index.astype(str))
        # candidate rows from train that belong to eligible identities:
        cand = train_df[train_df[identity_col].astype(str).isin(eligible_idents)]
        if len(cand) > 0:
            move = cand.sample(n=min(deficit, len(cand)), random_state=random_state).index.tolist()
            # move them:
            test_known_indices.extend(move)
            # remove from train_indices
            train_indices = [i for i in train_indices if i not in set(move)]

    # --- 5) Assemble the split labels -------------------------------------
    df["split"] = "train"
    df["open_state"] = "known"
    df.loc[test_unknown.index, "split"] = "test"
    df.loc[test_unknown.index, "open_state"] = "unknown"
    df.loc[test_known_indices, "split"] = "test"

    # --- 6) Optional: sanity checks & report -------------------------------
    report = {
        "n_total_images": n_total,
        "n_total_identities": n_ids,
        "n_unseen_identities": len(unseen_ids),
        "frac_unseen_identities": len(unseen_ids) / n_ids if n_ids else 0.0,
        "n_train": int((df["split"] == "train").sum()),
        "n_test_known": int(((df["split"] == "test") & (df["open_state"] == "known")).sum()),
        "n_test_unknown": int(((df["split"] == "test") & (df["open_state"] == "unknown")).sum()),
    }
    return df, report
