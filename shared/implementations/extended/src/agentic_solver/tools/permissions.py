from __future__ import annotations

from dataclasses import dataclass, field


class PermissionDeniedError(RuntimeError):
    pass


@dataclass(frozen=True)
class PermissionContext:
    allowed_permissions: set[str] = field(
        default_factory=lambda: {"read", "fake", "execute_fake", "execute_solver", "write_report"}
    )


def require_permission(permission: str, context: PermissionContext) -> None:
    if permission not in context.allowed_permissions:
        raise PermissionDeniedError(f"Permission denied for '{permission}'")
