"""Unified AI model provider adapter for FolioLamp (none / local / cloud).

Zero external dependencies (Python standard library only).
Supports:
- mode="none": model-free (zero network calls)
- mode="local": loopback-only OpenAI-compatible server (Magnitude, Ollama, vLLM, llama-server)
- mode="cloud": explicit opt-in HTTPS cloud APIs (openai_compat, anthropic, gemini)

Hard safety guarantees:
- API keys are read only from environment variables (never stored in config payloads).
- mode="local" strictly rejects non-loopback hostnames AND non-loopback DNS resolutions.
- mode="cloud" strictly requires allow_cloud=True, HTTPS (except explicit test loopback),
  disables HTTP redirects and environment proxies, and rejects all non-global IPs
  (private, loopback, link-local, CGNAT 100.64.0.0/10, multicast, reserved, unspecified)
  by pinning the TCP connection to the validated IP while preserving TLS SNI/cert checks.
- local_only=True requests are ALWAYS blocked before opening a socket in cloud mode.
"""

from __future__ import annotations

from dataclasses import dataclass
import http.client
import ipaddress
import json
import math
import os
import socket
import ssl
from typing import Any
from urllib import parse as urllib_parse


class ProviderError(RuntimeError):
    """Base error for model provider failures."""


class ProviderConfigError(ProviderError):
    """Raised when provider configuration violates safety or schema rules."""


class CloudBlockedError(ProviderError):
    """Raised when a local_only request is attempted against a cloud provider."""


class ProviderUnavailableError(ProviderError):
    """Raised when a configured provider cannot be reached or returns an error."""


_SUPPORTED_MODES = frozenset({"none", "local", "cloud"})
_SUPPORTED_PROTOCOLS = frozenset({"openai_compat", "anthropic", "gemini"})
MAX_RESPONSE_BYTES = 4 * 1024 * 1024  # 4 MiB

_EXTRA_BLOCKED_V4_NETS = (
    ipaddress.ip_network("100.64.0.0/10"),  # RFC 6598 CGNAT / Tailscale
    ipaddress.ip_network("198.18.0.0/15"),  # Benchmarking
    ipaddress.ip_network("240.0.0.0/4"),    # Reserved
)


def _is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    host = hostname.strip().lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_non_public_ip(ip_str: str) -> bool:
    addr = ipaddress.ip_address(ip_str)
    if (
        not addr.is_global
        or addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    ):
        return True
    if isinstance(addr, ipaddress.IPv4Address):
        if any(addr in net for net in _EXTRA_BLOCKED_V4_NETS):
            return True
    return False


def _resolve_and_validate_ip(
    hostname: str,
    port: int,
    *,
    mode: str,
    allow_insecure_loopback_for_test: bool,
) -> tuple[int, str]:
    """Resolve hostname and validate every returned IP against mode policy."""
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ProviderUnavailableError(f"DNS resolution failed: {type(exc).__name__}") from None
    if not infos:
        raise ProviderUnavailableError("DNS resolution returned no addresses")

    validated: list[tuple[int, str]] = []
    for family, _socktype, _proto, _canonname, sockaddr in infos:
        ip_str = sockaddr[0]
        try:
            addr = ipaddress.ip_address(ip_str)
        except ValueError:
            raise ProviderUnavailableError("invalid resolved IP address") from None

        if mode == "local":
            if not addr.is_loopback:
                raise ProviderConfigError(
                    f"local mode blocked non-loopback resolved IP for {hostname!r}"
                )
        elif mode == "cloud":
            if allow_insecure_loopback_for_test and _is_loopback_host(hostname):
                if not addr.is_loopback:
                    raise ProviderConfigError(
                        f"test loopback mode blocked non-loopback IP for {hostname!r}"
                    )
            else:
                if _is_non_public_ip(ip_str):
                    raise ProviderConfigError(
                        f"cloud mode blocked non-public resolved IP for {hostname!r}"
                    )
        validated.append((family, ip_str))

    return validated[0]


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection pinned to a pre-validated IP address (no proxy, no re-resolution)."""

    def __init__(self, host: str, port: int, pinned_ip: str, timeout: float):
        super().__init__(host=host, port=port, timeout=timeout)
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        self.sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection pinned to a pre-validated IP while preserving TLS SNI/cert checks."""

    def __init__(
        self,
        host: str,
        port: int,
        pinned_ip: str,
        timeout: float,
        context: ssl.SSLContext,
    ):
        super().__init__(host=host, port=port, timeout=timeout, context=context)
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)
        self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)


@dataclass(frozen=True)
class ModelConfig:
    mode: str = "none"  # "none" | "local" | "cloud"
    protocol: str = "openai_compat"  # "openai_compat" | "anthropic" | "gemini"
    base_url: str = ""
    chat_model: str = ""
    embed_model: str = ""
    api_key_env: str = ""
    allow_cloud: bool = False
    timeout_sec: float = 15.0
    allow_insecure_loopback_for_test: bool = False

    def validate(self) -> None:
        if self.mode not in _SUPPORTED_MODES:
            raise ProviderConfigError(f"unsupported mode: {self.mode!r}")
        if self.mode == "none":
            return
        if self.protocol not in _SUPPORTED_PROTOCOLS:
            raise ProviderConfigError(f"unsupported protocol: {self.protocol!r}")
        if not self.base_url:
            raise ProviderConfigError("base_url is required when mode is not 'none'")
        parsed = urllib_parse.urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ProviderConfigError(f"invalid base_url: {self.base_url!r}")
        if parsed.username or parsed.password:
            raise ProviderConfigError("userinfo in base_url is not allowed")

        if self.mode == "local":
            if not _is_loopback_host(parsed.hostname):
                raise ProviderConfigError(
                    f"local mode only allows loopback hosts, got {parsed.hostname!r}"
                )
        elif self.mode == "cloud":
            if not self.allow_cloud:
                raise ProviderConfigError("cloud mode requires explicit allow_cloud=True")
            if parsed.scheme != "https":
                if not (self.allow_insecure_loopback_for_test and _is_loopback_host(parsed.hostname)):
                    raise ProviderConfigError("cloud mode requires https:// base_url")
            if not self.api_key_env:
                raise ProviderConfigError("cloud mode requires api_key_env (env var name)")

        if self.timeout_sec <= 0 or self.timeout_sec > 300:
            raise ProviderConfigError("timeout_sec must be in (0, 300]")


class ModelProvider:
    """Thin stdlib HTTP client supporting local and cloud model endpoints."""

    def __init__(self, config: ModelConfig):
        config.validate()
        self.config = config

    def _resolve_api_key(self) -> str:
        if not self.config.api_key_env:
            return ""
        val = os.environ.get(self.config.api_key_env, "").strip()
        if self.config.mode == "cloud" and not val:
            raise ProviderConfigError(
                f"environment variable {self.config.api_key_env!r} is not set"
            )
        return val

    def _check_policy(self, *, local_only: bool) -> None:
        if self.config.mode == "none":
            raise ProviderUnavailableError("model provider is disabled (mode='none')")
        if local_only and self.config.mode == "cloud":
            raise CloudBlockedError("blocked cloud model call for local_only content")

    def _post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        parsed = urllib_parse.urlparse(url)
        hostname = parsed.hostname or ""
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        _family, pinned_ip = _resolve_and_validate_ip(
            hostname,
            port,
            mode=self.config.mode,
            allow_insecure_loopback_for_test=self.config.allow_insecure_loopback_for_test,
        )

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers = dict(headers)
        req_headers["Host"] = parsed.netloc
        req_headers["Content-Length"] = str(len(body))
        req_headers["Connection"] = "close"

        conn: http.client.HTTPConnection
        if parsed.scheme == "https":
            ctx = ssl.create_default_context()
            conn = _PinnedHTTPSConnection(hostname, port, pinned_ip, self.config.timeout_sec, ctx)
        else:
            conn = _PinnedHTTPConnection(hostname, port, pinned_ip, self.config.timeout_sec)

        try:
            conn.request("POST", path, body=body, headers=req_headers)
            resp = conn.getresponse()
            status = resp.status
            if 300 <= status < 400:
                raise ProviderUnavailableError(f"provider redirect blocked (HTTP {status})")
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ProviderUnavailableError("provider response exceeded size limit")
            if status < 200 or status >= 300:
                raise ProviderUnavailableError(f"provider HTTP {status}")
        except ProviderError:
            raise
        except (http.client.HTTPException, TimeoutError, OSError, ssl.SSLError) as exc:
            raise ProviderUnavailableError(f"provider unreachable: {type(exc).__name__}") from None
        finally:
            try:
                conn.close()
            except OSError:
                pass

        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderUnavailableError(f"invalid JSON from provider: {type(exc).__name__}") from None
        if not isinstance(data, dict):
            raise ProviderUnavailableError("provider response must be a JSON object")
        return data

    @staticmethod
    def _build_headers(
        auth_header: str,
        credential: str,
        *,
        bearer: bool = False,
        extra: dict[str, str] | None = None,
    ) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if extra:
            headers.update(extra)
        if credential:
            headers[auth_header] = f"Bearer {credential}" if bearer else credential
        return headers

    @staticmethod
    def _validate_vector(raw_vec: Any) -> list[float]:
        if not isinstance(raw_vec, list) or not raw_vec:
            raise ProviderUnavailableError("malformed embedding vector")
        out: list[float] = []
        for x in raw_vec:
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise ProviderUnavailableError("non-numeric embedding component")
            fx = float(x)
            if not math.isfinite(fx):
                raise ProviderUnavailableError("non-finite embedding component")
            out.append(fx)
        return out

    def embed(self, texts: list[str], *, local_only: bool = False) -> list[list[float]]:
        """Generate embedding vectors for texts (if embed_model is configured)."""
        self._check_policy(local_only=local_only)
        if not texts:
            return []
        if not self.config.embed_model:
            raise ProviderUnavailableError("embed_model is not configured")

        credential = self._resolve_api_key()
        base = self.config.base_url.rstrip("/")

        if self.config.protocol == "openai_compat":
            headers = self._build_headers("Authorization", credential, bearer=True)
            data = self._post_json(
                f"{base}/v1/embeddings",
                headers,
                {"model": self.config.embed_model, "input": texts},
            )
            items = data.get("data")
            if not isinstance(items, list) or len(items) != len(texts):
                raise ProviderUnavailableError("malformed embeddings response")

            ordered: list[list[float] | None] = [None] * len(texts)
            for pos, row in enumerate(items):
                if not isinstance(row, dict) or "embedding" not in row:
                    raise ProviderUnavailableError("malformed embedding row")
                idx = row.get("index", pos)
                if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= len(texts):
                    raise ProviderUnavailableError("invalid embedding index")
                if ordered[idx] is not None:
                    raise ProviderUnavailableError("duplicate embedding index")
                ordered[idx] = self._validate_vector(row["embedding"])
            if any(v is None for v in ordered):
                raise ProviderUnavailableError("missing embedding index")
            return [v for v in ordered if v is not None]

        if self.config.protocol == "gemini":
            headers = self._build_headers("x-goog-api-key", credential)
            vectors: list[list[float]] = []
            model_path = urllib_parse.quote(self.config.embed_model, safe="")
            for text in texts:
                data = self._post_json(
                    f"{base}/v1beta/models/{model_path}:embedContent",
                    headers,
                    {"content": {"parts": [{"text": text}]}},
                )
                emb = data.get("embedding", {}).get("values") if isinstance(data.get("embedding"), dict) else None
                vectors.append(self._validate_vector(emb))
            return vectors

        raise ProviderUnavailableError(
            f"embeddings not supported for protocol {self.config.protocol!r}"
        )

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        local_only: bool = False,
        max_tokens: int = 512,
    ) -> str:
        """Run a single grounded chat completion across local or cloud protocols."""
        self._check_policy(local_only=local_only)
        if not self.config.chat_model:
            raise ProviderUnavailableError("chat_model is not configured")

        credential = self._resolve_api_key()
        base = self.config.base_url.rstrip("/")

        if self.config.protocol == "openai_compat":
            headers = self._build_headers("Authorization", credential, bearer=True)
            data = self._post_json(
                f"{base}/v1/chat/completions",
                headers,
                {
                    "model": self.config.chat_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                },
            )
            try:
                content = data["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                raise ProviderUnavailableError("malformed openai_compat chat response") from None
            if not isinstance(content, str) or not content.strip():
                raise ProviderUnavailableError("empty or non-string chat content")
            return content.strip()

        if self.config.protocol == "anthropic":
            headers = self._build_headers(
                "x-api-key",
                credential,
                extra={"anthropic-version": "2023-06-01"},
            )
            data = self._post_json(
                f"{base}/v1/messages",
                headers,
                {
                    "model": self.config.chat_model,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                },
            )
            blocks = data.get("content")
            if not isinstance(blocks, list) or not blocks:
                raise ProviderUnavailableError("malformed anthropic response")
            parts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
            text = "\n".join(p for p in parts if p).strip()
            if not text:
                raise ProviderUnavailableError("empty anthropic response")
            return text

        if self.config.protocol == "gemini":
            headers = self._build_headers("x-goog-api-key", credential)
            model_path = urllib_parse.quote(self.config.chat_model, safe="")
            data = self._post_json(
                f"{base}/v1beta/models/{model_path}:generateContent",
                headers,
                {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {"temperature": 0.0, "maxOutputTokens": max_tokens},
                },
            )
            try:
                parts = data["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
            except (KeyError, IndexError, TypeError):
                raise ProviderUnavailableError("malformed gemini chat response") from None
            if not text:
                raise ProviderUnavailableError("empty gemini response")
            return text

        raise ProviderConfigError(f"unsupported protocol: {self.config.protocol!r}")
