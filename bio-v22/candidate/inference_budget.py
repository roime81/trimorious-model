"""Context budgeting for already formatted, tokenized prompts."""
def safe_max_new_tokens(input_tokens: int, requested: int, context_limit: int) -> int:
    for name, value in (("input_tokens", input_tokens), ("requested", requested), ("context_limit", context_limit)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    remaining = context_limit - input_tokens
    if remaining <= 0:
        raise ValueError("Input fills or exceeds model context; shorten the formatted prompt.")
    return min(requested, remaining)
