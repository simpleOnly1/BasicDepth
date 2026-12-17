"""Convert ordered temporal windows to native model inputs without crossing samples."""

import torch


def frame_pairs(offsets, matching):
    offsets = sorted(offsets)
    if not matching:
        # A monocular backbone predicts each view independently.
        return [(i, None) for i in offsets]
    if -1 not in offsets or any(b != a + 1 for a, b in zip(offsets, offsets[1:])):
        raise ValueError("Matching requires consecutive frames including -1 and 0")
    return [(target, ref) for ref, target in zip(offsets, offsets[1:])]


def prepare_window(adapter, batch, pairs):
    def frames(indices):
        x = torch.cat([batch["color_aug", i, 0] for i in indices])
        return x.permute(0, 2, 3, 1).mul(255).round().byte().contiguous().numpy()

    targets, refs = zip(*pairs)
    cameras = batch["K", 0].repeat(len(pairs), 1, 1)
    return adapter.batch(
        frames(targets), cameras, None if refs[0] is None else frames(refs)
    )
