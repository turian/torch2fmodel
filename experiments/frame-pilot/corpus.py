"""Reproducible sparse stereo PCM16 operands for the 32-case McGill pilot."""
from random import Random

SEED = 13872026


def cases():
    rng = Random(SEED)
    for index in range(32):
        # Cover opposite sides of the forward (2044) and reverse block boundaries,
        # plus tails on either side of the frame grid. Vary the channels independently.
        length = rng.choice((4096, 6144, 8192)) + rng.choice((-3, -1, 0, 1, 5))
        offset = rng.choice((-4, -1, 0, 1, 4))
        first = rng.choice((1, 1024, 2044, 2048)) + offset
        first = max(0, first)
        last = max(first + 10, length - rng.choice((8, 1024, 2044)) - 2 + offset)
        side = rng.randrange(2)
        kind = index % 4
        if kind == 0:
            # A sum at the threshold is isolated from the later strong burst.
            events = [[first + j, side, (-1) ** j * 40] for j in range(5)]
            events.append([last, 1 - side, 32767])
        elif kind == 1:
            events = [[first, 1, -32768], [last, 1, 201]]
        elif kind == 2:
            events = [[first, side, -201], [first + 6, 1 - side, 201],
                      [last - 7, side, -32768], [last, 1 - side, 32767]]
        else:
            total = (199, 200, 201, 0)[(index // 4) % 4]
            events = [[first, side, -total]] if total else []
        yield {"name": f"pilot-{index:02d}", "length": length, "events": events}
