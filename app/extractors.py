import asyncio
import io
import ipaddress
import re
import socket
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from urllib.parse import parse_qs, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
)
from youtube_transcript_api.proxies import GenericProxyConfig

from app.exceptions import ContentExtractionError

_MAX_REDIRECTS = 5
_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; AIUtilitiesBot/1.0; +https://github.com/ai-utilities)"
)
_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")
_RESEARCH_HOSTS = {
    "arxiv.org",
    "www.arxiv.org",
    "aclanthology.org",
    "openreview.net",
    "biorxiv.org",
    "www.biorxiv.org",
    "medrxiv.org",
    "www.medrxiv.org",
    "proceedings.mlr.press",
    "pubmed.ncbi.nlm.nih.gov",
    "www.semanticscholar.org",
    "semanticscholar.org",
}
_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}

TranscriptFetcher = Callable[[str], Awaitable[str]]


@dataclass(frozen=True)
class ExtractedContent:
    """Normalized content extracted from text, URLs, videos, or uploaded PDFs."""

    text: str
    source_type: str
    source_url: str | None = None
    title: str | None = None


def extract_single_url(raw: str) -> str | None:
    """Return a normalized http(s) URL if input is a single URL token, else None."""
    stripped = raw.strip()
    if not stripped or any(ch.isspace() for ch in stripped):
        return None
    candidate = f"https://{stripped}" if stripped.lower().startswith("www.") else stripped
    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        return None
    return candidate


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


async def _validate_public_url(url: str, *, resolve_dns: bool = True) -> None:
    """Reject non-HTTP(S) schemes, localhost, and private/internal IP addresses (SSRF guard)."""
    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ContentExtractionError("Invalid URL; only http and https links are supported")

    host = parsed.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise ContentExtractionError("URL points to a restricted or private network address")

    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if not _is_public_ip(literal_ip):
            raise ContentExtractionError("URL points to a restricted or private network address")
        return

    if not resolve_dns:
        return

    try:
        infos = await asyncio.to_thread(
            socket.getaddrinfo,
            host,
            None,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise ContentExtractionError(f"Could not resolve URL host: {host}") from exc

    for info in infos:
        addr = info[4][0]
        if not isinstance(addr, str):
            continue
        ip_str = addr.split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if not _is_public_ip(resolved_ip):
            raise ContentExtractionError("URL points to a restricted or private network address")


def _extract_youtube_video_id(url: str) -> str | None:
    """Extract the YouTube video ID from standard watch, short, shorts, live, or embed URLs."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in _YOUTUBE_HOSTS:
        return None

    path_parts = [part for part in parsed.path.split("/") if part]
    video_id: str | None = None
    if host in {"youtu.be", "www.youtu.be"} and path_parts:
        video_id = path_parts[0]
    elif parsed.path == "/watch":
        video_id = parse_qs(parsed.query).get("v", [None])[0]
    elif len(path_parts) >= 2 and path_parts[0] in {"shorts", "live", "embed"}:
        video_id = path_parts[1]

    if video_id and _VIDEO_ID_RE.match(video_id):
        return video_id
    return None


def _rewrite_arxiv_pdf_url(url: str) -> str | None:
    """Rewrite an arXiv /abs/<id> URL to its direct /pdf/<id>.pdf URL."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in {"arxiv.org", "www.arxiv.org"}:
        return None
    if parsed.path.startswith("/abs/"):
        paper_id = parsed.path[len("/abs/") :].strip("/")
        if paper_id:
            return f"https://arxiv.org/pdf/{paper_id}.pdf"
    return None


def _is_research_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in _RESEARCH_HOSTS


def _truncate_text(text: str, max_chars: int) -> str:
    cleaned = re.sub(r"[ \t]+", " ", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    suffix = "\n\n[Truncated due to input size limit.]"
    keep = max(100, max_chars - len(suffix))
    return cleaned[:keep].rstrip() + suffix


def _read_pdf_text_sync(pdf_bytes: bytes, max_chars: int) -> str:
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:
        raise ContentExtractionError("Invalid or corrupted PDF file") from exc

    pages: list[str] = []
    total_len = 0
    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""
        if not page_text.strip():
            continue
        pages.append(page_text.strip())
        total_len += len(page_text) + 2
        if total_len >= max_chars:
            break

    combined = "\n\n".join(pages).strip()
    if not combined:
        raise ContentExtractionError(
            "PDF contains no extractable text (it may be scanned or image-only)"
        )
    return _truncate_text(combined, max_chars)


def _extract_html(html: str, *, url: str, max_chars: int) -> ExtractedContent:
    soup = BeautifulSoup(html, "html.parser")
    title_tag = soup.find("title")
    title = title_tag.get_text(" ", strip=True) if title_tag is not None else None

    description: str | None = None
    meta_desc = soup.find("meta", attrs={"name": "description"})
    if meta_desc is not None:
        raw_desc = meta_desc.get("content")
        if isinstance(raw_desc, str) and raw_desc.strip():
            description = raw_desc.strip()

    for tag in soup(
        ["script", "style", "noscript", "svg", "iframe", "nav", "footer", "aside", "form"]
    ):
        tag.decompose()

    main_node = soup.find("article") or soup.find("main")
    main_text = main_node.get_text("\n", strip=True) if main_node is not None else ""
    if len(main_text) < 200:
        body_node = soup.find("body") or soup
        main_text = body_node.get_text("\n", strip=True)

    pieces: list[str] = []
    if description and description not in main_text[:500]:
        pieces.append(description)
    if main_text:
        pieces.append(main_text)

    combined = "\n\n".join(pieces).strip()
    if not combined:
        raise ContentExtractionError("Web page contains no readable text content")

    source_type = "research_paper" if _is_research_url(url) else "webpage"
    return ExtractedContent(
        text=_truncate_text(combined, max_chars),
        source_type=source_type,
        source_url=url,
        title=title or None,
    )


def _fetch_youtube_transcript_sync(video_id: str, proxy_url: str | None = None) -> str:
    proxy_config = (
        GenericProxyConfig(http_url=proxy_url, https_url=proxy_url)
        if proxy_url
        else None
    )
    api = YouTubeTranscriptApi(proxy_config=proxy_config)
    try:
        fetched = api.fetch(video_id, languages=("en", "en-US", "en-GB"))
    except NoTranscriptFound:
        try:
            transcript_list = api.list(video_id)
            first_transcript = next(iter(transcript_list), None)
            if first_transcript is None:
                raise ContentExtractionError("No transcript is available for this YouTube video")
            fetched = first_transcript.fetch()
        except ContentExtractionError:
            raise
        except (IpBlocked, RequestBlocked) as exc:
            raise ContentExtractionError(
                "YouTube blocked transcript access from this server IP (common on Vercel/cloud "
                "hosting). Set SUPADATA_API_KEY (free tier at https://supadata.ai) or "
                "YOUTUBE_PROXY_URL in environment variables, run locally, or paste the "
                "transcript text directly."
            ) from exc
        except Exception as exc:
            raise ContentExtractionError(
                "No transcript is available for this YouTube video"
            ) from exc
    except (IpBlocked, RequestBlocked) as exc:
        raise ContentExtractionError(
            "YouTube blocked transcript access from this server IP (common on Vercel/cloud "
            "hosting). Set SUPADATA_API_KEY (free tier at https://supadata.ai) or "
            "YOUTUBE_PROXY_URL in environment variables, run locally, or paste the "
            "transcript text directly."
        ) from exc
    except (TranscriptsDisabled, VideoUnavailable) as exc:
        raise ContentExtractionError(
            "YouTube transcripts are disabled or unavailable for this video"
        ) from exc
    except Exception as exc:
        raise ContentExtractionError(f"Failed to fetch YouTube transcript: {exc}") from exc

    segments = [snippet.text.strip() for snippet in fetched if snippet.text.strip()]
    transcript = " ".join(segments).strip()
    if not transcript:
        raise ContentExtractionError("YouTube video transcript is empty")
    return transcript


class ContentExtractor:
    """Extract readable text from plain input, YouTube links, PDFs, papers, and webpages."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient | None = None,
        transcript_fetcher: TranscriptFetcher | None = None,
        supadata_api_key: str | None = None,
        youtube_proxy_url: str | None = None,
        max_download_bytes: int | None = None,
        timeout_seconds: float = 20.0,
    ) -> None:
        self._http_client = http_client
        self._custom_transcript_fetcher = transcript_fetcher
        self._supadata_api_key = (
            supadata_api_key.strip() if supadata_api_key and supadata_api_key.strip() else None
        )
        self._youtube_proxy_url = (
            youtube_proxy_url.strip() if youtube_proxy_url and youtube_proxy_url.strip() else None
        )
        self._max_download_bytes = max_download_bytes
        self._timeout_seconds = timeout_seconds

    async def extract_pdf_bytes(
        self,
        pdf_bytes: bytes,
        *,
        source_url: str | None = None,
        title: str | None = None,
        source_type: str = "pdf",
        max_chars: int = 90_000,
    ) -> ExtractedContent:
        """Extract normalized text from raw PDF bytes."""
        text = await asyncio.to_thread(_read_pdf_text_sync, pdf_bytes, max_chars)
        return ExtractedContent(
            text=text,
            source_type=source_type,
            source_url=source_url,
            title=title,
        )

    async def _fetch_youtube_title(self, client: httpx.AsyncClient, video_id: str) -> str | None:
        oembed_url = (
            f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}"
            "&format=json"
        )
        try:
            resp = await client.get(oembed_url, timeout=5.0)
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload, dict) and isinstance(payload.get("title"), str):
                    return str(payload["title"]).strip() or None
        except Exception:
            return None
        return None

    async def _fetch_supadata_transcript(self, url: str) -> str:
        assert self._supadata_api_key is not None
        headers = {"x-api-key": self._supadata_api_key}
        params = {"url": url, "text": "true"}

        async def _perform(client: httpx.AsyncClient) -> httpx.Response:
            return await client.get(
                "https://api.supadata.ai/v1/transcript",
                params=params,
                headers=headers,
                timeout=self._timeout_seconds,
            )

        try:
            if self._http_client is not None:
                resp = await _perform(self._http_client)
            else:
                async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                    resp = await _perform(client)
        except httpx.TimeoutException as exc:
            raise ContentExtractionError("Timed out while fetching YouTube transcript") from exc
        except httpx.HTTPError as exc:
            raise ContentExtractionError(f"Failed to fetch YouTube transcript: {exc}") from exc

        if resp.status_code >= 400:
            raise ContentExtractionError(
                f"Failed to fetch YouTube transcript via Supadata (HTTP {resp.status_code})"
            )

        payload = resp.json()
        content = payload.get("content") if isinstance(payload, dict) else None
        if isinstance(content, str):
            transcript = content.strip()
        elif isinstance(content, list):
            parts = [
                str(item.get("text", "")).strip()
                for item in content
                if isinstance(item, dict) and str(item.get("text", "")).strip()
            ]
            transcript = " ".join(parts).strip()
        else:
            transcript = ""

        if not transcript:
            raise ContentExtractionError("YouTube video transcript is empty")
        return transcript

    async def _extract_youtube(self, url: str, video_id: str, max_chars: int) -> ExtractedContent:
        if self._custom_transcript_fetcher is not None:
            transcript = await self._custom_transcript_fetcher(video_id)
        elif self._supadata_api_key is not None:
            transcript = await self._fetch_supadata_transcript(url)
        else:
            transcript = await asyncio.to_thread(
                _fetch_youtube_transcript_sync,
                video_id,
                self._youtube_proxy_url,
            )

        title: str | None = None
        if self._http_client is not None:
            title = await self._fetch_youtube_title(self._http_client, video_id)
        else:
            async with httpx.AsyncClient(timeout=5.0) as client:
                title = await self._fetch_youtube_title(client, video_id)

        return ExtractedContent(
            text=_truncate_text(transcript, max_chars),
            source_type="youtube",
            source_url=url,
            title=title,
        )

    async def _download_url(self, url: str) -> tuple[bytes, str, str]:
        resolve_dns = self._http_client is None
        current_url = url
        headers = {"User-Agent": _DEFAULT_USER_AGENT}

        async def _perform(client: httpx.AsyncClient) -> tuple[bytes, str, str]:
            nonlocal current_url
            for _ in range(_MAX_REDIRECTS + 1):
                await _validate_public_url(current_url, resolve_dns=resolve_dns)
                async with client.stream(
                    "GET",
                    current_url,
                    headers=headers,
                    follow_redirects=False,
                    timeout=self._timeout_seconds,
                ) as resp:
                    if resp.status_code in {301, 302, 303, 307, 308}:
                        location = resp.headers.get("location")
                        if not location:
                            raise ContentExtractionError("URL returned a redirect without Location")
                        current_url = urljoin(current_url, location)
                        continue
                    if resp.status_code >= 400:
                        raise ContentExtractionError(
                            f"Failed to fetch URL (HTTP {resp.status_code})"
                        )
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in resp.aiter_bytes():
                        total += len(chunk)
                        if (
                            self._max_download_bytes is not None
                            and total > self._max_download_bytes
                        ):
                            raise ContentExtractionError(
                                "Remote file exceeds maximum allowed download size"
                            )
                        chunks.append(chunk)
                    content_type = resp.headers.get("content-type", "").lower()
                    return b"".join(chunks), content_type, current_url
            raise ContentExtractionError("URL exceeded maximum redirect limit")

        try:
            if self._http_client is not None:
                return await _perform(self._http_client)
            async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                return await _perform(client)
        except ContentExtractionError:
            raise
        except httpx.TimeoutException as exc:
            raise ContentExtractionError("Timed out while fetching the URL") from exc
        except httpx.HTTPError as exc:
            raise ContentExtractionError(f"Failed to fetch URL: {exc}") from exc

    async def _extract_http_url(
        self,
        url: str,
        *,
        max_chars: int,
        force_source_type: str | None = None,
    ) -> ExtractedContent:
        raw_bytes, content_type, final_url = await self._download_url(url)
        is_pdf = (
            "application/pdf" in content_type
            or urlparse(final_url).path.lower().endswith(".pdf")
            or raw_bytes[:5] == b"%PDF-"
        )
        if is_pdf:
            source_type = force_source_type or (
                "research_paper" if _is_research_url(final_url) else "pdf"
            )
            return await self.extract_pdf_bytes(
                raw_bytes,
                source_url=final_url,
                source_type=source_type,
                max_chars=max_chars,
            )

        if "text/plain" in content_type or "text/markdown" in content_type:
            decoded = raw_bytes.decode("utf-8", errors="replace").strip()
            if not decoded:
                raise ContentExtractionError("Fetched text document is empty")
            source_type = force_source_type or (
                "research_paper" if _is_research_url(final_url) else "webpage"
            )
            return ExtractedContent(
                text=_truncate_text(decoded, max_chars),
                source_type=source_type,
                source_url=final_url,
            )

        html = raw_bytes.decode("utf-8", errors="replace")
        extracted = _extract_html(html, url=final_url, max_chars=max_chars)
        if force_source_type is not None:
            return ExtractedContent(
                text=extracted.text,
                source_type=force_source_type,
                source_url=extracted.source_url,
                title=extracted.title,
            )
        return extracted

    async def extract_from_input(
        self, raw_input: str, *, max_chars: int = 90_000
    ) -> ExtractedContent:
        """Detect whether input is plain text or a URL and extract text accordingly."""
        url = extract_single_url(raw_input)
        if url is None:
            return ExtractedContent(text=raw_input, source_type="text")

        await _validate_public_url(url, resolve_dns=self._http_client is None)

        video_id = _extract_youtube_video_id(url)
        if video_id is not None:
            return await self._extract_youtube(url, video_id, max_chars)

        arxiv_pdf_url = _rewrite_arxiv_pdf_url(url)
        if arxiv_pdf_url is not None:
            try:
                return await self._extract_http_url(
                    arxiv_pdf_url,
                    max_chars=max_chars,
                    force_source_type="research_paper",
                )
            except ContentExtractionError:
                return await self._extract_http_url(
                    url,
                    max_chars=max_chars,
                    force_source_type="research_paper",
                )

        return await self._extract_http_url(url, max_chars=max_chars)
