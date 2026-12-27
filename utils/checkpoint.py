import torch


def _checkpoint_keys(model):
    """Keys saved in a trainable checkpoint: trainable params + buffers."""
    state_keys = set(model.state_dict().keys())
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    buffers = {n for n, _ in model.named_buffers() if n in state_keys}
    return (trainable | buffers) & state_keys


def trainable_state_dict(model):
    """Trainable parameters plus persistent buffers.

    Frozen pretrained backbone weights are skipped so checkpoints stay small
    and the pretrained base is preserved when the checkpoint is loaded.
    """
    keep = _checkpoint_keys(model)
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if k in keep}


def save_trainable(model, path):
    torch.save(trainable_state_dict(model), path)


def load_trainable(model, path, device=None):
    state = torch.load(path, map_location=device, weights_only=True)
    expected = _checkpoint_keys(model)
    got = set(state.keys())
    missing = sorted(expected - got)
    unexpected = sorted(got - expected)
    if missing or unexpected:
        raise RuntimeError(
            f'Checkpoint key mismatch for {path}: '
            f'missing={missing}, unexpected={unexpected}')
    full_state = model.state_dict()
    full_state.update(state)
    return model.load_state_dict(full_state, strict=True)
