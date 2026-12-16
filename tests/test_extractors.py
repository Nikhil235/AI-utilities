import io

import httpx
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import IpBlocked

from app.exceptions import ContentExtractionError
from app.extractors import ContentExtractor, extract_single_url


def _make_pdf_bytes(text: str | None) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    if text is not None:
        font = writer._add_object(
            DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_extract_single_url_detects_urls_and_ignores_plain_text() -> None:
    assert extract_single_url("https://example.com/post") == "https://example.com/post"
    assert extract_single_url("  www.example.com/paper  ") == "https://www.example.com/paper"
    assert extract_single_url("Read https://example.com please") is None
    assert extract_single_url("Short note.") is None
    assert extract_single_url("ftp://example.com/file") is None


async def test_plain_text_passes_through_without_network() -> None:
    extractor = ContentExtractor()
    result = await extractor.extract_from_input("Brief plain text note.")
    assert result.source_type == "text"
    assert result.source_url is None
    assert result.text == "Brief plain text note."


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://youtube.com/shorts/dQw4w9WgXcQ",
    ],
)
async def test_youtube_url_extracts_transcript_and_title(url: str) -> None:
    async def fake_transcript(video_id: str) -> str:
        assert video_id == "dQw4w9WgXcQ"
        return "Hello world from YouTube captions."

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"title": "Demo Video Title"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        extractor = ContentExtractor(http_client=client, transcript_fetcher=fake_transcript)
        result = await extractor.extract_from_input(url)

    assert result.source_type == "youtube"
    assert result.source_url == url
    assert result.title == "Demo Video Title"
    assert "Hello world from YouTube captions." in result.text


async def test_arxiv_abs_url_rewrites_to_pdf_and_extracts_research_paper() -> None:
    pdf_bytes = _make_pdf_bytes("Attention Is All You Need abstract and findings.")
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(
            200,
            headers={"content-type": "application/pdf"},
            content=pdf_bytes,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        extractor = ContentExtractor(http_client=client)
        result = await extractor.extract_from_input("https://arxiv.org/abs/1706.03762")

    assert requested_urls == ["https://arxiv.org/pdf/1706.03762.pdf"]
    assert result.source_type == "research_paper"
    assert result.source_url == "https://arxiv.org/pdf/1706.03762.pdf"
    assert "Attention Is All You Need" in result.text


async def test_remote_pdf_and_direct_pdf_bytes_extract_text() -> None:
    pdf_bytes = _make_pdf_bytes("Quarterly financial report summary.")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/pdf"},
            content=pdf_bytes,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        extractor = ContentExtractor(http_client=client)
        remote_res = await extractor.extract_from_input("https://example.com/report.pdf")
        local_res = await extractor.extract_pdf_bytes(pdf_bytes, source_url="upload.pdf")

    assert remote_res.source_type == "pdf"
    assert "Quarterly financial report summary." in remote_res.text
    assert local_res.source_type == "pdf"
    assert local_res.source_url == "upload.pdf"
    assert "Quarterly financial report summary." in local_res.text


async def test_empty_pdf_raises_content_extraction_error() -> None:
    empty_pdf = _make_pdf_bytes(None)
    extractor = ContentExtractor()
    with pytest.raises(ContentExtractionError, match="no extractable text"):
        await extractor.extract_pdf_bytes(empty_pdf)


async def test_blog_html_strips_boilerplate_and_extracts_article() -> None:
    html = """
    <html>
      <head>
        <title>Engineering Blog Post</title>
        <meta name="description" content="How we cut latency in half.">
      </head>
      <body>
        <nav>Home | Pricing | Login</nav>
        <script>console.log("ignore me");</script>
        <article>
          <h1>FastAPI Optimization</h1>
          <p>Moving blocking I/O to async workers cut p99 latency across all regions.
          We also introduced structured JSON schemas to validate every model output
          before returning responses to callers.</p>
        </article>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=html)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        extractor = ContentExtractor(http_client=client)
        result = await extractor.extract_from_input("https://example.com/blog/latency")

    assert result.source_type == "webpage"
    assert result.title == "Engineering Blog Post"
    assert "FastAPI Optimization" in result.text
    assert "How we cut latency in half." in result.text
    assert "ignore me" not in result.text
    assert "Pricing" not in result.text
    assert "Copyright 2026" not in result.text


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://127.0.0.1:8000/secret",
        "http://localhost:3000/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
    ],
)
async def test_ssrf_blocks_private_and_localhost_urls(blocked_url: str) -> None:
    extractor = ContentExtractor()
    with pytest.raises(ContentExtractionError, match="restricted or private"):
        await extractor.extract_from_input(blocked_url)


async def test_youtube_uses_supadata_when_api_key_configured() -> None:
    seen_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.supadata.ai":
            seen_headers.update(dict(request.headers))
            assert request.url.params.get("text") == "true"
            assert request.url.params.get("url") == "https://www.youtube.com/watch?v=7lCL2P8krEc"
            return httpx.Response(200, json={"content": "Transcript fetched via Supadata."})
        return httpx.Response(200, json={"title": "Supadata Video"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        extractor = ContentExtractor(http_client=client, supadata_api_key="test-supadata-key")
        result = await extractor.extract_from_input("https://www.youtube.com/watch?v=7lCL2P8krEc")

    assert seen_headers.get("x-api-key") == "test-supadata-key"
    assert result.source_type == "youtube"
    assert result.title == "Supadata Video"
    assert result.text == "Transcript fetched via Supadata."


async def test_youtube_ip_blocked_returns_clean_cloud_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_fetch(self: YouTubeTranscriptApi, video_id: str, **kwargs: object) -> object:
        raise IpBlocked(video_id)

    monkeypatch.setattr(YouTubeTranscriptApi, "fetch", fake_fetch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        extractor = ContentExtractor(http_client=client)
        with pytest.raises(ContentExtractionError) as exc_info:
            await extractor.extract_from_input("https://www.youtube.com/watch?v=7lCL2P8krEc")

    message = str(exc_info.value)
    assert "SUPADATA_API_KEY" in message
    assert "YOUTUBE_PROXY_URL" in message
