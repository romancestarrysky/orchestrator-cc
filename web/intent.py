"""LLM-based intent classification for orchestrator-cc chat.

Classifies user prompts into structured Intents (capability, complexity,
collaboration_mode, reasoning, confidence) using Ollama. Falls back to
keyword matching on Ollama failure or invalid JSON.

Spec: /home/morgan/文档/my/orchestrator-cc/2026-07-28-v2-intelligence-plan.md Task 1.1
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
import httpx


@dataclass(frozen=True)
class Intent:
    """Classified intent for a user prompt."""
    capability: str               # 'code_generate' | 'reasoning' | 'long_context' | 'code_execute'
    complexity: int                # 1-5
    collaboration_mode: str        # 'single' | 'review' | 'best_of' | 'consensus'
    reasoning: str                 # brief explanation
    confidence: float              # 0.0-1.0


INTENT_PROMPT = """You are an intent classifier for a multi-agent system. Given a user prompt, classify it into a structured intent.

Output ONLY valid JSON (no markdown):
{{
  "capability": "code_generate" | "reasoning" | "long_context" | "code_execute",
  "complexity": 1-5,
  "collaboration_mode": "single" | "review" | "best_of" | "consensus",
  "reasoning": "<one sentence>",
  "confidence": 0.0-1.0
}}

Capability guidance:
- code_generate: writing new code, scripts, functions
- code_execute: running existing code, shell commands
- reasoning: explaining, comparing, analyzing
- long_context: summarizing or analyzing long documents (>=500 chars)

Complexity guidance:
- 1: trivial (greeting, single lookup)
- 2: simple (one-shot answer)
- 3: moderate (multi-step but linear)
- 4: complex (multiple perspectives help)
- 5: hard (definitely needs multiple agents)

Collaboration mode guidance:
- single: simple task, one agent suffices
- review: code or analysis where quality matters, want a second opinion
- best_of: design decisions, creative tasks, want multiple options
- consensus: factual questions with multiple valid answers

User prompt:
{prompt}

Recent context (last 3 messages, if any):
{context}
"""


def _keyword_fallback(prompt: str) -> Intent:
    """Use keyword matching when Ollama is unavailable."""
    p = prompt.lower()
    if any(kw in p for kw in ["long", "全文", "整个文档", "full document", "summarize", "总结"]):
        capability = "long_context"
    elif any(kw in p for kw in ["写", "implement", "实现", "function", "class", "脚本", "script", "python", "javascript", "typescript"]):
        capability = "code_generate"
    elif any(kw in p for kw in ["算法", "algorithm", "数学", "math", "complexity", "复杂度"]):
        capability = "code_generate"
    elif any(kw in p for kw in ["执行", "run", "execute", "shell", "command", "运行"]):
        capability = "code_execute"
    elif any(kw in p for kw in ["对比", "compare", "analyze", "分析", "explain", "解释", "what", "how", "why", "如何", "为什么", "什么"]):
        capability = "reasoning"
    else:
        capability = "reasoning"

    return Intent(
        capability=capability,
        complexity=2,
        collaboration_mode='single',
        reasoning='keyword fallback (Ollama unavailable)',
        confidence=0.5,
    )


class IntentClassifier:
    """LLM-based intent classification using Ollama."""

    def __init__(self, model: str = 'qwen2.5:7b', base_url: str = 'http://localhost:11434'):
        self.model = model
        self.base_url = base_url

    async def _call_ollama(self, prompt: str, model: str) -> str:
        """Call Ollama's /api/generate endpoint. Returns raw text response."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                f'{self.base_url}/api/generate',
                json={
                    'model': model,
                    'prompt': prompt,
                    'stream': False,
                    'options': {'temperature': 0.0},
                },
            )
            r.raise_for_status()
            data = r.json()
            return data.get('response', '')

    async def classify(
        self,
        prompt: str,
        recent_messages: list[dict] | None = None,
    ) -> Intent:
        """Classify the user prompt. Falls back to keyword matching if Ollama unavailable."""
        context_str = ''
        if recent_messages:
            context_lines = [f"[{m.get('author', '?')}] {m.get('content', '')[:200]}" for m in recent_messages[-3:]]
            context_str = '\n'.join(context_lines)

        full_prompt = INTENT_PROMPT.format(prompt=prompt, context=context_str or '(none)')

        try:
            raw = await self._call_ollama(full_prompt, self.model)
            return self._parse_llm_response(raw, prompt)
        except Exception:
            return _keyword_fallback(prompt)

    def _parse_llm_response(self, raw: str, original_prompt: str = "") -> Intent:
        """Parse Ollama's text response into an Intent.

        Falls back to keyword matching using the *original* prompt (not the
        LLM's raw response) when JSON can't be parsed or fields are invalid.
        """
        match = re.search(r'\{[^{}]*"capability"[^{}]*\}', raw, re.DOTALL)
        if not match:
            return _keyword_fallback(original_prompt or raw)

        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return _keyword_fallback(original_prompt or raw)

        capability = data.get('capability', 'reasoning')
        if capability not in ('code_generate', 'reasoning', 'long_context', 'code_execute'):
            capability = 'reasoning'

        complexity = data.get('complexity', 2)
        if not isinstance(complexity, int) or complexity < 1 or complexity > 5:
            complexity = 2

        mode = data.get('collaboration_mode', 'single')
        if mode not in ('single', 'review', 'best_of', 'consensus'):
            mode = 'single'

        confidence = float(data.get('confidence', 0.5))
        confidence = max(0.0, min(1.0, confidence))

        reasoning = str(data.get('reasoning', ''))[:200]

        return Intent(
            capability=capability,
            complexity=complexity,
            collaboration_mode=mode,
            reasoning=reasoning,
            confidence=confidence,
        )