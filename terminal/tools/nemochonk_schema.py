"""Build standard JSON Schema for positional extraction with known fields."""


def integer_array_schema(count, fixed=None):
    """Constrain known positions only. Validate the rest after generation.

    Keys are zero-based. The schema travels in the normal GCOMP payload.
    """
    if type(count) is not int or count < 0:
        raise ValueError("expected a nonnegative array length")
    fixed = {} if fixed is None else fixed
    if not isinstance(fixed, dict) or any(
        type(index) is not int or index < 0 or index >= count or type(value) is not int
        for index, value in fixed.items()
    ):
        raise ValueError("expected in-bounds indices and integer values")
    schema = {"type": "array", "items": {"type": "integer"}, "minItems": count, "maxItems": count}
    if fixed:
        # Even the smallest positional constraint needs more than ten
        # bytes per slot. Reject huge sparse offsets before allocating.
        if max(fixed) >= 512 * 1024 // 10:
            raise ValueError("positional constraints exceed the GCOMP frame limit")
        schema["prefixItems"] = [
            {"const": fixed[i]} if i in fixed else {"type": "integer"}
            for i in range(max(fixed) + 1)
        ]
    return schema
