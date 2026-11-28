import traceback


def serializable_training_error(exc: BaseException, *, rank: int, stage: str) -> RuntimeError:
    formatted = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return RuntimeError(
        "Actor training failed "
        f"(rank={rank}, stage={stage}, original={type(exc).__name__}):\n"
        f"{formatted}"
    )
