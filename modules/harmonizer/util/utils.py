import numpy as np
import torch
from absl import logging


def set_seed(seed: int):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)


def align_pretrained_state_dict(state_dict, model_state_dict):
    """Drop frozen sine/cosine tables whose length differs from this model.

    Those tables are rebuilt at init for the configured time grid. A size
    mismatch in any learned weight is a real checkpoint error.
    """
    frozen_tables = ("emb_h_encoder", "emb_h_decoder")
    for key in list(state_dict):
        if key not in model_state_dict:
            continue
        checkpoint = state_dict[key]
        model = model_state_dict[key]
        if checkpoint.shape == model.shape:
            continue
        if key.endswith(frozen_tables):
            length = model.shape[0]
            grid = f"400 x {length // 400}" if length % 400 == 0 else str(length)
            logging.info(
                "Keeping the sine/cosine table for %s built at %s %s. "
                "Checkpoint table is %s.",
                key,
                grid,
                tuple(model.shape),
                tuple(checkpoint.shape),
            )
            del state_dict[key]
            continue
        raise RuntimeError(
            f"Pretrained weight {key} has shape {tuple(checkpoint.shape)}, "
            f"model expects {tuple(model.shape)}."
        )
    return state_dict


def set_logger(log_level="info", fname=None):
    import logging as _logging

    handler = logging.get_absl_handler()
    formatter = _logging.Formatter("%(asctime)s - %(filename)s - %(message)s")
    handler.setFormatter(formatter)
    logging.set_verbosity(log_level)
    if fname is not None:
        handler = _logging.FileHandler(fname)
        handler.setFormatter(formatter)
        logging.get_absl_logger().addHandler(handler)
