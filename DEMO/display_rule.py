"""Presentation filter only. An estimate is never fed back as an observation."""
from math import hypot, isfinite

def withheld_reason(step, last_box, velocity):
    """Return None for an eligible B2 prediction, otherwise the reason to hide it."""
    if step < 1 or step > 6:
        return 'past_window'
    height = float(last_box[3] - last_box[1])
    if velocity is None or not isfinite(height) or height <= 0:
        return 'no_history'
    distance = hypot(*velocity) * step
    if not isfinite(distance) or distance > .25 * height:
        return 'high_travel'
    return None
