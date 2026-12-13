from __future__ import annotations


class RagError(Exception):
    """Base domain error."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str, *, status_code: int | None = None, error_code: str | None = None):
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code


class UnsupportedDocumentError(RagError):
    status_code = 415
    error_code = "unsupported_document"


class DocumentNotFoundError(RagError):
    status_code = 404
    error_code = "document_not_found"


class DocumentParseError(RagError):
    status_code = 422
    error_code = "document_parse_error"


class PromptInjectionDetectedError(RagError):
    status_code = 400
    error_code = "prompt_injection_detected"

    def __init__(self, message: str, *, matched_rules: list[str] | None = None):
        super().__init__(message)
        self.matched_rules = matched_rules or []


class PayloadTooLargeError(RagError):
    status_code = 413
    error_code = "payload_too_large"


class UpstreamLLMError(RagError):
    status_code = 502
    error_code = "upstream_llm_error"
