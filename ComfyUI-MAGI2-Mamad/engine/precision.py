"""How many bits per weight the SSD can bring, and how long the steps take."""
SIZE = 57.98                                                                              # GB per step for one bit per weight


def seconds(bits, kept, disk, gpu, whole=None):
    """Of every step. About 90% of what is kept in memory is needed again in the next step (counted on two real clips)."""
    if whole:                                                                             # GB per step of a file with one size: what is kept is needed again
        return [max(gpu, (whole - (min(kept, whole) if i else 0)) / disk) for i, _ in enumerate(bits)]
    return [max(gpu, (SIZE * b - (.9 * min(kept, SIZE * b) if i else 0)) / disk) for i, b in enumerate(bits)]


def free(kept, disk, gpu):
    """The most bits that the SSD brings while the card works, so that nobody waits."""
    return max((b for b in (round(1.4 + .05 * i, 2) for i in range(53)) if seconds([1, b], kept, disk, gpu)[1] <= gpu + 1e-6), default=1.)


def text(bits):
    """The short form that the setting 'bits' takes: 1*1+2.25*15"""
    parts = []
    for b in bits:
        if parts and parts[-1][0] == b:
            parts[-1][1] += 1
        else:
            parts.append([b, 1])
    return "+".join(f"{b:g}*{n}" for b, n in parts)
