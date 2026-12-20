"""Vision compatibility surface for the shared reviewed sampling clock."""
from Data_Process.common import timeline as _timeline

# Include private timestamp helpers used by calibration and legacy callers.
globals().update({name: getattr(_timeline, name) for name in dir(_timeline)
                  if not name.startswith("__")})
