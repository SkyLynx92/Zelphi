"""FastAPI application factory, middleware, and error handlers."""

import logging
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from services.api.app.config import Settings, get_settings
from services.api.app.rate_limit import InMemorySlidingWindowRateLimiter, check_public_rate_limit
from services.api.app.routes.analysis import router as analysis_router
from services.api.app.routes.anomaly import router as anomaly_router
from services.api.app.routes.auth import router as auth_router
from services.api.app.routes.clustering import router as clustering_router
from services.api.app.routes.datasets import router as datasets_router
from services.api.app.routes.experiments import router as experiments_router
from services.api.app.routes.explanations import router as explanations_router
from services.api.app.routes.health import router as health_router
from services.api.app.routes.preprocessing import router as preprocessing_router
from services.api.app.routes.projects import router as projects_router
from services.api.app.routes.reports import router as reports_router
from services.api.app.schemas import ErrorEnvelope

logger = logging.getLogger("zelphi.api")

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _resolve_request_id(request: Request) -> str:
    existing = getattr(request.state, "request_id", None)
    if isinstance(existing, str) and existing:
        return existing
    incoming = request.headers.get("X-Request-ID", "").strip()
    if _REQUEST_ID_PATTERN.fullmatch(incoming):
        return incoming
    return str(uuid4())


def _error_response(
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    details: dict[str, Any] | list[dict[str, Any]] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    envelope = ErrorEnvelope(
        code=code,
        message=message,
        details=details,
        request_id=request_id,
    )
    response = JSONResponse(
        status_code=status_code,
        content=envelope.model_dump(mode="json"),
        headers=dict(headers) if headers else None,
    )
    response.headers["X-Request-ID"] = request_id
    return response


def _apply_security_headers(response: Response, path: str) -> None:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    is_production = resolved_settings.app_env == "production"
    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        docs_url=None if is_production else "/docs",
        redoc_url=None if is_production else "/redoc",
        openapi_url=None if is_production else "/openapi.json",
    )
    application.state.settings = resolved_settings
    application.state.rate_limiter = InMemorySlidingWindowRateLimiter(
        max_keys=resolved_settings.rate_limit_max_keys
    )

    @application.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = _resolve_request_id(request)
        request.state.request_id = request_id
        started = time.perf_counter()

        has_auth = bool(request.headers.get("Authorization", "").strip())
        if request.method != "OPTIONS" and not has_auth:
            decision = check_public_rate_limit(request)
            if decision is not None and not decision.allowed:
                response: Response = _error_response(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    code="HTTP_429",
                    message=(
                        "Too many requests from this client. "
                        f"Try again in {decision.retry_after_seconds} seconds."
                    ),
                    request_id=request_id,
                    headers={"Retry-After": str(decision.retry_after_seconds)},
                )
                _apply_security_headers(response, request.url.path)
                return response

        response = await call_next(request)
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        _apply_security_headers(response, request.url.path)
        logger.info(
            "method=%s path=%s status=%s duration_ms=%s request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request_id,
        )
        return response

    # Register CORSMiddleware last so it runs outermost (handles OPTIONS preflight
    # and attaches CORS headers to early middleware responses such as 429).
    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID", "Accept"],
        expose_headers=[
            "X-Request-ID",
            "Content-Disposition",
            "X-Zelphi-Security-Warning",
            "Retry-After",
        ],
    )

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        request_id = _resolve_request_id(request)
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed"
        headers = dict(exc.headers) if exc.headers else {}
        if exc.status_code == status.HTTP_401_UNAUTHORIZED and not any(
            k.lower() == "www-authenticate" for k in headers
        ):
            headers["WWW-Authenticate"] = "Bearer"
        return _error_response(
            status_code=exc.status_code,
            code=f"HTTP_{exc.status_code}",
            message=detail,
            request_id=request_id,
            headers=headers or None,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        request_id = _resolve_request_id(request)
        sanitized_errors: list[dict[str, Any]] = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return _error_response(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="VALIDATION_ERROR",
            message="Request validation failed",
            request_id=request_id,
            details=sanitized_errors,
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        request_id = _resolve_request_id(request)
        logger.exception("Unhandled API error request_id=%s", request_id, exc_info=exc)
        return _error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
            request_id=request_id,
        )

    application.include_router(health_router)
    application.include_router(auth_router)
    application.include_router(projects_router)
    application.include_router(datasets_router)
    application.include_router(analysis_router)
    application.include_router(preprocessing_router)
    application.include_router(clustering_router)
    application.include_router(anomaly_router)
    application.include_router(experiments_router)
    application.include_router(explanations_router)
    application.include_router(reports_router)
    return application


app = create_app()
