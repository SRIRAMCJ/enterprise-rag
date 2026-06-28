"""
LLM generator service.

Connects to a locally running Ollama instance hosting the Qwen3 model
and generates answers from retrieved context using LangChain's
chat integration.
"""

from __future__ import annotations

from typing import List

from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, BaseMessage

from app.config import get_settings
from app.services.retriever import RetrievedChunk
from app.utils.logger import get_logger, Timer

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = """You are an Enterprise Knowledge Assistant.

Answer ONLY using the provided context.

Do NOT make up information.

If information is unavailable say "I couldn't find this information in the uploaded documents."

Always cite the source.

Context:
{context}

Question:
{question}"""


class GeneratorService:
    """Generate answers using the Qwen3 model via Ollama.

    The service maintains a conversation memory (configurable window
    size) so that follow-up questions benefit from prior context.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._llm = ChatOllama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=settings.llm_temperature,
            top_p=settings.llm_top_p,
            num_predict=settings.llm_max_tokens,
        )
        self._memory_window = settings.memory_window
        self._conversation_history: List[BaseMessage] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        question: str,
        retrieved_chunks: List[RetrievedChunk],
    ) -> str:
        """Generate an answer for *question* using *retrieved_chunks*.

        The retrieved chunks are formatted into a context block that is
        injected into the system prompt.  Conversation history (last N
        messages) is prepended so the model can handle follow-up
        questions.

        Parameters
        ----------
        question:
            The user's natural-language question.
        retrieved_chunks:
            Chunks retrieved by the :class:`RetrieverService`.

        Returns
        -------
        str
            The generated answer.
        """
        context = self._format_context(retrieved_chunks)

        system_msg = SystemMessage(
            content=PROMPT_TEMPLATE.format(context=context, question=question)
        )

        # Build the message list: system prompt + recent history + current question
        messages: List[BaseMessage] = [system_msg]
        messages.extend(self._get_recent_history())
        messages.append(HumanMessage(content=question))

        with Timer("llm_generation") as t:
            response = self._llm.invoke(messages)

        answer = response.content if isinstance(response.content, str) else str(response.content)

        logger.info("LLM generated answer in %.2f seconds (%d chars)", t.elapsed, len(answer))

        # Update conversation memory
        self._conversation_history.append(HumanMessage(content=question))
        self._conversation_history.append(AIMessage(content=answer))
        self._trim_history()

        return answer

    def clear_memory(self) -> None:
        """Clear the conversation history."""
        self._conversation_history.clear()
        logger.info("Conversation memory cleared")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_context(chunks: List[RetrievedChunk]) -> str:
        """Format retrieved chunks into a readable context block.

        Each chunk is annotated with its source document and page number
        so that the LLM can cite them in its answer.
        """
        if not chunks:
            return "No relevant context available."

        parts: List[str] = []
        for i, chunk in enumerate(chunks, 1):
            citation = f"[Source: {chunk.document_name}, Page {chunk.page_number}]"
            parts.append(f"{citation}\n{chunk.text}")

        return "\n\n---\n\n".join(parts)

    def _get_recent_history(self) -> List[BaseMessage]:
        """Return the most recent conversation messages up to the window size."""
        window = self._memory_window * 2  # each turn = Human + AI message
        return self._conversation_history[-window:]

    def _trim_history(self) -> None:
        """Keep only the most recent messages within the memory window."""
        max_messages = self._memory_window * 2
        if len(self._conversation_history) > max_messages:
            self._conversation_history = self._conversation_history[-max_messages:]
