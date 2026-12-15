"""Fixed-cell derivative and two incorrect detection implementations."""
import torch

from torch2fmodel.detection import mcgill_detection


def check_detection_gradient():
    # One active band with different channel winners. Only the right test
    # excitation moves, so Qc changes through sensitivity within its -2 cell.
    reference = torch.ones((2, 109), dtype=torch.float64)
    test = torch.ones_like(reference)
    reference[:, 0] = torch.tensor([10**5.925, 10**0.75], dtype=torch.float64)
    test[:, 0] = torch.tensor([10**6, 10.0], dtype=torch.float64)
    direction = torch.zeros_like(test)
    direction[1, 0] = 1.0
    test.requires_grad_()
    base = mcgill_detection(reference, test)
    p, q = base.probability, base.steps
    if not (p[0, 0] > p[1, 0] and q[1, 0] > q[0, 0] and base.pc > 0.5):
        raise AssertionError("The injected band must give opposite winners and a detected frame")
    coupled_q = q.gather(0, p.argmax(dim=0, keepdim=True)).sum()
    wrong_floor = base.signed_db.floor().abs() / base.sensitivity
    if coupled_q == base.qc or wrong_floor[1, 0] == q[1, 0]:
        raise AssertionError("Detection stage failed a winner or truncation control")

    def fingerprint(out):
        return (out.signed_db > 0, out.level > 0, out.trunc_db,
                out.probability == out.probability.amax(dim=0),
                out.steps == out.steps.amax(dim=0), out.pc > 0.5)

    expected = fingerprint(base)
    slope = torch.autograd.grad(base.qc, test)[0][1, 0].item()
    estimates = []
    for h in (1e-4, 3e-5, 1e-5):
        sides = [mcgill_detection(reference, test.detach() + sign * h * direction)
                 for sign in (-1, 1)]
        for side in sides:
            if not all(torch.equal(a, b) for a, b in zip(fingerprint(side), expected, strict=True)):
                raise AssertionError(f"Detection branch changed at step {h}")
        fd = ((sides[1].qc - sides[0].qc) / (2 * h)).item()
        if not (slope > 0 and abs(fd - slope) <= 2e-7 * slope):
            raise AssertionError(f"Qc derivative mismatch at {h}: {fd} versus {slope}")
        estimates.append(fd)
    return {"autograd_qc": slope, "centered_qc": estimates,
            "pc": base.pc.item(), "qc": base.qc.item(),
            "coupled_winner_qc": coupled_q.item(), "floor_before_abs_q": wrong_floor[1, 0].item()}
