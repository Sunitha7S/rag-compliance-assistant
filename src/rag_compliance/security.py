"""Response hardening, request-size limiting and rate limiting.

The limits exist because this service can be configured to call a paid LLM API.
An unauthenticated, unlimited endpoint in front of a metered backend is a billing
incident waiting to happen, and an unbounded request body is an OOM waiting to
happen. Safe defaults are on; they are relaxed by configuration, not by
forgetting to add them.

The response headers exist because the service now serves HTML as well as JSON,
and a document response is a different threat surface from an API response.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import re
import threading
import time
from collections import OrderedDict

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)

# An API response should be able to load, frame and reach absolutely nothing.
API_CSP = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"

_INLINE_STYLE_RE = re.compile(r"<style[^>]*>(.*?)</style>", re.DOTALL | re.IGNORECASE)
_INLINE_SCRIPT_RE = re.compile(
    r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", re.DOTALL | re.IGNORECASE
)


def _sha256_source(body: str) -> str:
    digest = hashlib.sha256(body.encode("utf-8")).digest()
    return f"'sha256-{base64.b64encode(digest).decode('ascii')}'"


def html_csp_for(page: str) -> str:
    """Build a Content-Security-Policy that permits exactly this page's own code.

    The demo page carries its CSS and JS inline, which normally forces
    ``'unsafe-inline'`` — a policy that permits every injected script as well as
    the intended one, i.e. no policy at all. Hashing the inline blocks instead
    keeps the page a single self-contained file *and* keeps the policy strict:
    anything the browser did not receive from this file is refused.

    The hashes are derived from the page at startup rather than pasted into a
    constant, so editing the markup cannot silently leave a stale hash behind and
    break the demo in production while every test still passes.
    """
    sources = [_sha256_source(body) for body in _INLINE_SCRIPT_RE.findall(page)]
    styles = [_sha256_source(body) for body in _INLINE_STYLE_RE.findall(page)]
    return "; ".join(
        [
            "default-src 'none'",
            "script-src " + " ".join(sources) if sources else "script-src 'none'",
            "style-src " + " ".join(styles) if styles else "style-src 'none'",
            # The page calls POST /query on its own origin and nothing else.
            "connect-src 'self'",
            "img-src 'none'",
            "frame-ancestors 'none'",
            "base-uri 'none'",
            "form-action 'none'",
        ]
    )


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach hardening headers to every response.

    Outermost in the stack on purpose: a 413 from the body limiter and a 429 from
    the rate limiter are responses too, and headers that only appear on the happy
    path are not a security control.

    The policy is chosen by content type rather than by route, so a JSON response
    gets the locked-down API policy and the demo page gets the hashed one without
    either having to know the other exists.

    ``exempt_paths`` covers FastAPI's interactive docs. Swagger UI is third-party
    and loads its assets from a CDN, so it cannot run under either policy. The
    honest options are to weaken the policy for every response or to exempt the
    two documentation routes and say so; this does the latter.
    """

    def __init__(
        self,
        app,
        api_csp: str = API_CSP,
        html_csp: str | None = None,
        exempt_paths: frozenset[str] = frozenset({"/docs", "/redoc"}),
    ) -> None:
        super().__init__(app)
        self.api_csp = api_csp
        self.html_csp = html_csp
        self.exempt_paths = exempt_paths

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)

        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        # no-referrer rather than the browser default: a question typed into the
        # demo can end up in a URL, and this service has no reason to leak where
        # a visitor came from to anywhere.
        response.headers.setdefault("Referrer-Policy", "no-referrer")

        if request.url.path in self.exempt_paths:
            return response

        is_html = response.headers.get("content-type", "").startswith("text/html")
        policy = self.html_csp if (is_html and self.html_csp) else self.api_csp
        response.headers.setdefault("Content-Security-Policy", policy)
        return response


class _BodyTooLarge(Exception):
    """Raised from the wrapped receive channel when the body exceeds the cap."""


class BodySizeLimitMiddleware:
    """Reject oversized request bodies with 413.

    Written as raw ASGI rather than on ``BaseHTTPMiddleware`` deliberately.
    Enforcing a limit means inspecting the request body, and a
    ``BaseHTTPMiddleware`` that consumes ``request.stream()`` leaves the
    downstream handler with an empty body — every POST then fails validation with
    a 422 that looks nothing like its actual cause. Wrapping the ``receive``
    channel counts bytes without consuming them.

    ``Content-Length`` is checked first so an oversized upload is refused before
    it is read. The header is advisory, so bytes are also counted as they stream:
    a chunked request that omits it would otherwise walk straight past the check.
    """

    def __init__(self, app, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    await self._error(send, 400, "invalid Content-Length header")
                    return
                if declared > self.max_bytes:
                    await self._error(send, 413, self._message())
                    return
                break

        received = 0
        response_started = False

        async def counting_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _BodyTooLarge
            return message

        async def tracking_send(message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except _BodyTooLarge:
            logger.warning("request body exceeded %d bytes", self.max_bytes)
            # Only safe to write a 413 if the handler has not begun responding.
            if not response_started:
                await self._error(send, 413, self._message())

    def _message(self) -> str:
        return f"request body exceeds {self.max_bytes} bytes"

    async def _error(self, send, status: int, detail: str) -> None:
        response = JSONResponse({"detail": detail}, status_code=status)
        await response(
            {"type": "http"},
            lambda: {"type": "http.request", "body": b"", "more_body": False},
            send,
        )


class TokenBucket:
    """Classic token bucket: sustained ``rate`` with a burst allowance.

    A bucket refills continuously rather than resetting on a window boundary,
    which avoids the burst-at-the-boundary behaviour of fixed windows.
    """

    __slots__ = ("capacity", "tokens", "refill_rate", "updated")

    def __init__(self, capacity: float, refill_rate: float, now: float) -> None:
        self.capacity = capacity
        self.tokens = capacity
        self.refill_rate = refill_rate
        self.updated = now

    def consume(self, now: float, amount: float = 1.0) -> bool:
        elapsed = max(0.0, now - self.updated)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.updated = now
        if self.tokens >= amount:
            self.tokens -= amount
            return True
        return False

    def retry_after(self, amount: float = 1.0) -> float:
        deficit = max(0.0, amount - self.tokens)
        return deficit / self.refill_rate if self.refill_rate > 0 else 0.0


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Token-bucket rate limiting, keyed by the most trustworthy caller address.

    Behind no proxy the peer address is the caller. Behind one, the peer address
    is the *proxy*, so every visitor shares a bucket and the limit stops being
    per-client — which is why ``X-Forwarded-For`` exists and why reading it
    correctly matters.

    ``X-Forwarded-For`` is a list that each hop **appends** to, so the entries on
    the left are the ones the client supplied and the entries on the right are
    the ones proxies observed. Reading the leftmost entry — the obvious
    implementation, and the one this class used to have — means keying on a value
    the caller chose, so anyone can mint a fresh bucket per request and the limit
    is not a limit at all.

    So the key is counted from the **right**: ``trusted_proxy_hops`` says how many
    proxies actually stand in front of this service, and entry ``-hops`` is the
    address the outermost trusted proxy saw. Zero — the default — ignores the
    header entirely and uses the peer address, which is always safe and merely
    coarse. Setting it too high is the dangerous direction: it reaches back into
    the attacker-controlled part of the list. Do not set it without measuring the
    real chain length; ``docs/deployment.md`` explains how.

    Buckets are held in a bounded LRU map: an unbounded dict keyed by client
    address is itself a memory-exhaustion vector.
    """

    def __init__(
        self,
        app,
        requests: int,
        window_s: float,
        burst: int,
        exempt_paths: frozenset[str] = frozenset({"/health", "/ready", "/docs", "/openapi.json"}),
        max_clients: int = 10_000,
        trusted_proxy_hops: int = 0,
    ) -> None:
        super().__init__(app)
        self.refill_rate = requests / window_s if window_s > 0 else 0.0
        self.capacity = float(max(burst, 1))
        self.exempt_paths = exempt_paths
        self.max_clients = max_clients
        self.trusted_proxy_hops = max(0, trusted_proxy_hops)
        self._buckets: OrderedDict[str, TokenBucket] = OrderedDict()
        self._lock = threading.Lock()

    def _client_key(self, request: Request) -> str:
        peer = request.client.host if request.client else "unknown"
        hops = self.trusted_proxy_hops
        if not hops:
            return peer

        forwarded = request.headers.get("x-forwarded-for")
        if not forwarded:
            return peer

        parts = [part.strip() for part in forwarded.split(",") if part.strip()]
        if len(parts) < hops:
            # The header is shorter than the chain we were told to expect, so the
            # request did not arrive the way this service is configured for.
            # Falling back to the peer address is coarse; trusting a short header
            # would mean reading a value the caller wrote.
            logger.warning(
                "x-forwarded-for has %d entries, fewer than the %d configured hops; "
                "keying on the peer address instead",
                len(parts),
                hops,
            )
            return peer
        return parts[-hops]

    def _allow(self, key: str) -> tuple[bool, float]:
        now = time.monotonic()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = TokenBucket(self.capacity, self.refill_rate, now)
                self._buckets[key] = bucket
                if len(self._buckets) > self.max_clients:
                    self._buckets.popitem(last=False)
            else:
                self._buckets.move_to_end(key)
            allowed = bucket.consume(now)
            return allowed, bucket.retry_after()

    async def dispatch(self, request: Request, call_next):
        if request.url.path in self.exempt_paths:
            return await call_next(request)

        key = self._client_key(request)
        allowed, retry_after = self._allow(key)
        if not allowed:
            logger.warning("rate limit exceeded client=%s path=%s", key, request.url.path)
            return JSONResponse(
                {"detail": "rate limit exceeded"},
                status_code=429,
                headers={"Retry-After": str(max(1, int(retry_after + 0.999)))},
            )
        return await call_next(request)
