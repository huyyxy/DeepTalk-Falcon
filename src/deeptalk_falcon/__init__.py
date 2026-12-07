from .runtime import Falcon as Falcon


def __getattr__(name):
    if name == "FalconExtractorFactory":
        from .offline import FalconExtractorFactory

        return FalconExtractorFactory
    if name in ("AudioChunk", "LiveFace", "Stream"):
        from . import stream

        return getattr(stream, name)
    raise AttributeError(name)
