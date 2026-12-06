"""
Decoder layers per pipeline stage.

A layout counts the decoder layers of each DualPipeV chunk in execution order. Rank r holds stages
r and stage_count - 1 - r, whose counts the overlapped schedule needs within one layer.
"""


def resolve_layout(
    layout: tuple[int, ...] | None, num_layers: int, stage_count: int
) -> tuple[int, ...]:
    """
    The given layout, or the default when None. Layers are spread as evenly as possible, with any
    remainder kept off the two edge stages, which also hold embed_tokens and norm plus lm_head.
    """
    if layout is None:
        base, remainder = divmod(num_layers, stage_count)
        layers = [base] * stage_count
        for _ in range(remainder):
            min_val = min(layers)
            best = next((i for i in range(1, stage_count - 1) if layers[i] == min_val), None)
            if best is None:
                best = layers.index(min_val)
            layers[best] += 1
        layout = tuple(layers)
    assert len(layout) == stage_count and sum(layout) == num_layers, layout
    pairs = zip(layout, reversed(layout))
    assert all(abs(a - b) <= 1 for a, b in pairs), layout
    return layout


def stage_layers(layout: tuple[int, ...], stage_index: int) -> range:
    """
    Global ids of the decoder layers in one stage.
    """
    begin = sum(layout[:stage_index])
    return range(begin, begin + layout[stage_index])
