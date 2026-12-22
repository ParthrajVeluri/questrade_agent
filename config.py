"""Application settings, read from the `.config` file next to this module.

The defaults below apply to any setting the file leaves out. Questrade credentials
are not settings; they are kept in `.env`.
"""

from __future__ import annotations

import tomllib
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

CONFIG_FILE = Path(__file__).resolve().parent / ".config"

PositiveInt = Annotated[int, Field(gt=0)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Currency = Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
Amount = Annotated[Decimal, Field(gt=0, allow_inf_nan=False)]


class ConfigError(ValueError):
    """The `.config` file cannot be used."""


class _Section(BaseModel):
    # Unknown names are rejected so that a typo is not silently ignored.
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSettings(_Section):
    name: str = "qwen3:4b-instruct-2507-q4_K_M"
    base_url: str = "http://localhost:11434"
    # The instructions and tool definitions alone need about 2,100 tokens.
    context_tokens: Annotated[int, Field(ge=4096)] = 8192
    max_output_tokens: PositiveInt = 1536
    temperature: Annotated[float, Field(ge=0, le=2)] = 0
    keep_alive: str = "1h"

    @model_validator(mode="after")
    def _leave_room_for_input(self) -> ModelSettings:
        if self.max_output_tokens > self.context_tokens // 2:
            raise ValueError("max_output_tokens must be at most half of context_tokens")
        return self


class AgentSettings(_Section):
    max_tool_calls: PositiveInt = 8
    history_turns: PositiveInt = 6
    max_rows_written_by_model: PositiveInt = 3


class OrderSettings(_Section):
    max_quantity: PositiveInt = 500
    max_value: dict[Currency, Amount] = {"CAD": Decimal(5000), "USD": Decimal(5000)}
    approval_seconds: PositiveInt = 300
    max_previews_per_minute: PositiveInt = 10
    duplicate_window_seconds: PositiveInt = 60


class McpSettings(_Section):
    server: Literal["local", "questrade"] = "local"


class OpenCodeSettings(_Section):
    directory: str = "~/questrade-opencode"


class QuestradeSettings(_Section):
    request_timeout_seconds: PositiveFloat = 15


class SpeechToTextSettings(_Section):
    enabled: bool = False
    model_size: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "en"
    silence_threshold: PositiveFloat = 0.02
    silence_seconds: PositiveFloat = 1.0
    min_speech_seconds: PositiveFloat = 0.3
    max_wait_seconds: PositiveFloat = 10.0


class Pyttsx3Settings(_Section):
    voice: str = "mb-us1"
    rate: PositiveInt = 150
    volume: Annotated[float, Field(ge=0, le=1)] = 0.9


class KokoroSettings(_Section):
    voice: str = "af_heart"
    speed: PositiveFloat = 1.0
    language: str = "en-us"


class TextToSpeechSettings(_Section):
    enabled: bool = False
    engine: Literal["pyttsx3", "kokoro"] = "pyttsx3"
    pyttsx3: Pyttsx3Settings = Pyttsx3Settings()
    kokoro: KokoroSettings = KokoroSettings()


class Settings(_Section):
    debug: bool = True
    model: ModelSettings = ModelSettings()
    agent: AgentSettings = AgentSettings()
    orders: OrderSettings = OrderSettings()
    mcp: McpSettings = McpSettings()
    opencode: OpenCodeSettings = OpenCodeSettings()
    questrade: QuestradeSettings = QuestradeSettings()
    speech_to_text: SpeechToTextSettings = SpeechToTextSettings()
    text_to_speech: TextToSpeechSettings = TextToSpeechSettings()


def load_settings(path: Path = CONFIG_FILE) -> Settings:
    """Read and check a config file; a missing file means all defaults."""
    try:
        values = tomllib.loads(path.read_text(encoding="utf-8"))
        return Settings.model_validate(values)
    except FileNotFoundError:
        return Settings()
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"Cannot read {path}: {error}") from error
    except ValidationError as error:
        problems = "\n".join(
            f"  {'.'.join(map(str, item['loc']))}: {item['msg']}"
            for item in error.errors()
        )
        raise ConfigError(f"Invalid settings in {path}:\n{problems}") from error


try:
    settings = load_settings()
except ConfigError as error:
    # Never fall back to defaults: an order limit might have been meant to be lower.
    raise SystemExit(str(error)) from None
