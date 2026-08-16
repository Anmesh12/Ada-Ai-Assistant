"""Media tool interfaces for Ada.

These adapters deliberately do not fake generation. Configure a real provider
behind the supplied callables when image/video generation is enabled.
"""
from collections.abc import Callable
from typing import Any


class MediaTools:
    def __init__(
        self,
        image_generator: Callable[[str], Any] | None = None,
        video_generator: Callable[[str], Any] | None = None,
    ) -> None:
        self.image_generator = image_generator
        self.video_generator = video_generator

    def generate_image(self, prompt: str) -> Any:
        if not self.image_generator:
            raise RuntimeError("No image-generation provider configured.")
        return self.image_generator(prompt)

    def generate_video(self, prompt: str) -> Any:
        if not self.video_generator:
            raise RuntimeError("No video-generation provider configured.")
        return self.video_generator(prompt)
