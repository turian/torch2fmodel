"""Compare dense tensor values exactly, including the sign of zero."""
import torch


def same_bits(left, right):
    if left.shape != right.shape or left.dtype != right.dtype or left.device != right.device:
        return False

    def as_bytes(tensor):
        return tensor.detach().contiguous().reshape(-1).view(torch.uint8)

    return torch.equal(as_bytes(left), as_bytes(right))
