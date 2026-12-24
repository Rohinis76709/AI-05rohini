# errors.py: defines the error contract shared by the FastAPI service and the Streamlit dashboard

from openai import APIConnectionError, APITimeoutError, OpenAIError, RateLimitError


# Explain how to recover when saved vectors do not match the configured embedding model.
INDEX_MODEL_MISMATCH = (
    "The saved index was built with a different embedding model. Delete the DATA_DIR folder "
    "(on Streamlit Cloud, reboot the app), then index the documents again."
)


# Report an unusable setting; the message is written to be shown to the operator.
class ConfigurationError(ValueError):
    pass


# Report a document the caller must correct; the message is safe to return to clients.
class InvalidDocumentError(ValueError):
    pass


# Map an exception to an HTTP status and a message that never exposes paths, keys, or internals.
def describe_error(error: Exception) -> tuple[int, str]:
    if isinstance(error, InvalidDocumentError):
        return 422, str(error)
    if isinstance(error, ConfigurationError):
        return 503, str(error)
    if isinstance(error, RateLimitError):
        return 503, "The Gemini rate limit or quota was reached. Try again later or check your quota."
    if isinstance(error, APITimeoutError):
        return 504, "The Gemini request timed out. Try again."
    # Timeouts subclass connection errors, so they must be matched first.
    if isinstance(error, APIConnectionError):
        return 502, "Could not reach Gemini. Check the network connection and try again."
    if isinstance(error, OpenAIError):
        return 502, (
            f"The Gemini request failed ({type(error).__name__}). "
            "Check OPENAI_API_KEY and the configured models."
        )
    return 500, "The request could not be completed. See the server logs for details."
