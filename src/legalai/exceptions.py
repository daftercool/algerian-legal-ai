"""Project exception hierarchy."""


class LegalAIError(Exception):
    """Base error."""


class ExtractionError(LegalAIError):
    """Document text extraction failed."""


class DatasetValidationError(LegalAIError):
    """JSONL dataset failed validation."""


class ModelNotTrainedError(LegalAIError):
    """A required trained model artifact is missing."""


class RetrievalError(LegalAIError):
    """Retrieval backend failure."""


class GeminiError(LegalAIError):
    """Gemini call failed after retries or returned invalid JSON."""


class GeminiUnavailableError(GeminiError):
    """Gemini credentials/SDK missing."""


class PrivacyError(LegalAIError):
    """Text appears to contain private data and must not leave the machine."""


class HardwareError(LegalAIError):
    """Requested training mode is not feasible on detected hardware."""
