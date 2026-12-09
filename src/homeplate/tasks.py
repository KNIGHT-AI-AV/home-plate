"""What people want to do locally, grouped the way the site and CLI present them."""
from __future__ import annotations

TASKS = {
    # Text
    "chat": {"group": "Text", "label": "Chat and writing", "kinds": ["text"], "min_ctx": 4096, "target_ctx": 8192,
             "min_tps": 8, "good_tps": 25},
    "code": {"group": "Text", "label": "Coding help", "kinds": ["text"], "min_ctx": 8192, "target_ctx": 16384,
             "min_tps": 10, "good_tps": 30},
    "agent": {"group": "Text", "label": "Agents and tool use", "kinds": ["text"], "needs": ["tools"],
              "min_ctx": 16384, "target_ctx": 32768, "min_tps": 12, "good_tps": 35},
    "embeddings": {"group": "Text", "label": "Search and embeddings", "kinds": ["embedding"], "min_ctx": 512,
                   "target_ctx": 8192},
    # Vision
    "vision": {"group": "Vision", "label": "Understand images and OCR", "kinds": ["text"], "needs": ["vision"],
               "min_ctx": 4096, "target_ctx": 8192, "min_tps": 6, "good_tps": 20},
    # Image
    "text-to-image": {"group": "Image", "label": "Make images from text", "kinds": ["diffusion"]},
    "image-edit": {"group": "Image", "label": "Edit images", "kinds": ["diffusion"]},
    "upscale": {"group": "Image", "label": "Upscale images", "kinds": ["upscaler"]},
    # Video
    "text-to-video": {"group": "Video", "label": "Make video from text", "kinds": ["diffusion"]},
    "image-to-video": {"group": "Video", "label": "Animate a photo", "kinds": ["diffusion"]},
    # Audio
    "speech-to-text": {"group": "Audio", "label": "Transcribe speech", "kinds": ["stt"]},
    "text-to-speech": {"group": "Audio", "label": "Read text aloud", "kinds": ["tts"]},
    "music": {"group": "Audio", "label": "Make music and sound", "kinds": ["music"]},
    # 3D
    "3d": {"group": "3D", "label": "Make 3D models", "kinds": ["3d"]},
}

ALIASES = {"tool-use": "agent", "tools": "agent", "embedding": "embeddings", "ocr": "vision", "image": "text-to-image",
           "t2i": "text-to-image", "stt": "speech-to-text", "asr": "speech-to-text", "transcribe": "speech-to-text",
           "tts": "text-to-speech", "video": "text-to-video", "i2v": "image-to-video", "t2v": "text-to-video",
           "img2img": "image-edit", "inpaint": "image-edit", "sound": "music", "audio": "music"}

TEXT_TASKS = ("chat", "code", "agent", "vision")


def resolve(task: str) -> str:
    t = (task or "").strip().lower()
    t = ALIASES.get(t, t)
    if t not in TASKS:
        raise ValueError(f"unknown task '{task}'. Known: {', '.join(TASKS)}")
    return t
