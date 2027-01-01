"""Fixed native B200 offline support profiles at 30 Hz. No hardware access."""

CONTRACT = "argo.v41b.200.support.right.v1"
STEPS = 540


def support_command(step, profile):
    """Return dimensionless s for one decision; neither speed nor measured load."""
    if type(step) is not int or not 0 <= step < STEPS:
        raise ValueError("Expected a zero-based integer decision in [0,539]")
    if profile == "stand":
        return 0.0
    if profile != "right60":
        raise ValueError("Unsupported profile")
    if step < 180 or step >= 389:
        return 0.0
    if step >= 239 and step < 330:
        return -0.2
    f = (step - 179) / 60 if step < 239 else (389 - step) / 60
    return -0.2 * f * f * (3 - 2 * f)
