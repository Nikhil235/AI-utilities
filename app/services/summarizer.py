from app.ai_base import AIResult, AIService
from app.extractors import ContentExtractor, ExtractedContent
from app.prompts.summarization import SYSTEM_PROMPT
from app.schemas.summarize import Summary, SummaryRequest, SummaryStyle


class Summarizer:
    """Service for structured document, URL, video, paper, and PDF summarization."""

    def __init__(
        self,
        ai: AIService,
        extractor: ContentExtractor | None = None,
        max_extracted_chars: int = 90_000,
    ) -> None:
        self._ai = ai
        self._extractor = extractor or ContentExtractor()
        self._max_extracted_chars = max_extracted_chars

    async def _summarize_extracted(
        self,
        extracted: ExtractedContent,
        *,
        style: SummaryStyle,
        max_bullet_points: int,
        include_action_items: bool,
    ) -> AIResult[Summary]:
        instructions = [
            SYSTEM_PROMPT,
            f"Summary style: {style.value}.",
            f"Use at most {max_bullet_points} key points.",
        ]
        if not include_action_items:
            instructions.append("Do not include action items.")

        if extracted.source_type == "text":
            user_prompt = extracted.text
        else:
            meta_lines = [f"Source type: {extracted.source_type}"]
            if extracted.title:
                meta_lines.append(f"Source title: {extracted.title}")
            if extracted.source_url:
                meta_lines.append(f"Source URL: {extracted.source_url}")
            user_prompt = "\n".join(meta_lines) + f"\n\nContent:\n{extracted.text}"

        ai_result = await self._ai.structured_completion(
            system_prompt="\n".join(instructions),
            user_prompt=user_prompt,
            response_model=Summary,
            temperature=0.1,
            utility="summarize",
        )
        enriched = ai_result.data.model_copy(
            update={
                "source_type": extracted.source_type,
                "source_url": extracted.source_url,
            }
        )
        return AIResult(
            data=enriched,
            input_tokens=ai_result.input_tokens,
            output_tokens=ai_result.output_tokens,
            total_tokens=ai_result.total_tokens,
            model=ai_result.model,
        )

    async def summarize(self, request: SummaryRequest) -> AIResult[Summary]:
        """Summarize plain text or extract and summarize content from a supported URL."""
        extracted = await self._extractor.extract_from_input(
            request.text,
            max_chars=self._max_extracted_chars,
        )
        return await self._summarize_extracted(
            extracted,
            style=request.style,
            max_bullet_points=request.max_bullet_points,
            include_action_items=request.include_action_items,
        )

    async def summarize_pdf(
        self,
        pdf_bytes: bytes,
        *,
        filename: str,
        style: SummaryStyle,
        max_bullet_points: int,
        include_action_items: bool,
    ) -> AIResult[Summary]:
        """Extract text from uploaded PDF bytes and return a structured summary."""
        extracted = await self._extractor.extract_pdf_bytes(
            pdf_bytes,
            source_url=filename,
            source_type="pdf",
            max_chars=self._max_extracted_chars,
        )
        return await self._summarize_extracted(
            extracted,
            style=style,
            max_bullet_points=max_bullet_points,
            include_action_items=include_action_items,
        )
