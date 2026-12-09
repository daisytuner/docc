from typing import TypeVar

_T = TypeVar("_T")


def expect_type(value: object, expected_type: type[_T]) -> _T:
    assert isinstance(
        value, expected_type
    ), f"Expected {expected_type.__name__}, got {type(value).__name__}"
    return value
