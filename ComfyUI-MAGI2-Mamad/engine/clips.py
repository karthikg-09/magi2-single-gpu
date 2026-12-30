"""Several clips that share one reading of the experts: how many at once."""
from . import lora, precision, settings as S


def share_out(clips, tokens, file, index, device, disk, ram_gb, held_gb, pictures, quality, bits, slow, levels, layers=None, keep=None, spare=S.KEEP, card=None, free_ram=None, loras=(), min_bits=None, lora_gb=None):
    """How many clips to compute at once: the number that ends soonest by calculation, and the smaller one if it is about as quick.
    More clips share the reading, but push more of the trunk out of the card, which takes RAM from the experts. card, free_ram: GB of a PC to plan for, and lora_gb of its LoRAs on the card, without their files."""
    best, sizes, free_ram = (1, float("inf")), S.layer_sizes(file), S.free_ram_gb() if free_ram is None else free_ram
    lora_gb = lora.size_gb(loras) if lora_gb is None else lora_gb
    for n in range(1, clips + 1):
        try:
            share, away = S.choose_card(None, tokens + 1000, file, index, device, lora_gb, layers, keep, n, spare, card)
        except S.CardFull:
            break
        away_gb, ram = sum(sizes[i] for i in away) / 1e9 + lora.size_gb(loras, True), S.auto_ram(index, free_ram, held_gb, pictures) if ram_gb is None else ram_gb
        if n > 1 and S.host_gb(ram, index, away_gb) + S.RAM_RESERVE > free_ram + held_gb:
            break
        stay, _ = S.split_ram(ram, disk, index, away_gb, n)
        budget = S.choose_bits(tokens, disk, stay + share, quality, slow, levels, bits == "rise", n) if bits in (None, "rise") else bits
        budget = [max(b, m) for b, m in zip(budget, S.least_bits(min_bits, levels, loras, bits not in (None, "rise")))]
        total = -(-clips // n) * sum(precision.seconds(budget, stay + share, disk, slow * n * S.gpu_seconds(tokens), index.get("gb")))
        if total < .97 * best[1]:
            best = n, total
    return best[0]
