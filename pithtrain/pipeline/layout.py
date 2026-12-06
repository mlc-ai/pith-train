"""
Decoder layers per pipeline stage.

A layout counts the decoder layers of each DualPipeV chunk in execution order. Rank r holds stages
r and stage_count - 1 - r, whose counts the overlapped schedule needs within one layer.
"""


def default_layout(num_layers: int, stage_count: int) -> tuple[int, ...]:
    """
    Layers are spread as evenly as possible, with any remainder kept off the two edge stages, which
    also hold embed_tokens and norm plus lm_head.
    """
    base, remainder = divmod(num_layers, stage_count)
    layers = [base] * stage_count
    for _ in range(remainder):
        min_val = min(layers)
        best = next((i for i in range(1, stage_count - 1) if layers[i] == min_val), None)
        if best is None:
            best = layers.index(min_val)
        layers[best] += 1
    return tuple(layers)


def stage_layers(layout: tuple[int, ...], stage_index: int) -> range:
    """
    Global ids of the decoder layers in one stage.
    """
    begin = sum(layout[:stage_index])
    return range(begin, begin + layout[stage_index])
