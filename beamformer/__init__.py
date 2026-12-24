"""BeamFormer core library package."""


def __getattr__(name):
    # Loaded on first use, so the training commands do not import the inference code.
    if name in ("BeamFormer", "BeamPrediction"):
        from . import api
        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
