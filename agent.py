"""
Multi-LLM Agent Framework - Autonomous AI agent with tool use and memory.

Supports multi-provider routing: Anthropic → OpenAI → OpenRouter → DeepSeek → Groq
with persistent memory, tool execution, and autonomous planning.
"""

import os
import sys
import json
import time
import uuid
import logging
import asyncio
import hashlib
from enum import Enum
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from abc import ABC, abstractmethod

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


# ─── Configuration ───────────────────────────────────────────────────────────

MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "10"))
TRACE_ENABLED = os.getenv("TRACE_ENABLED", "true").lower() == "true"


# ─── Data Models ─────────────────────────────────────────────────────────────

class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


@dataclass
class Message:
    role: MessageRole
    content: str
    tool_call: Optional[dict] = None
    tool_result: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)


@dataclass
class ToolCall:
    name: str
    arguments: dict
    call_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])


@dataclass
class AgentResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    iterations: int = 0
    tokens_used: int = 0
    provider: str = ""
    trace: list[dict] = field(default_factory=list)


class ToolSchema(BaseModel):
    name: str
    description: str
    parameters: dict = Field(default_factory=dict)


# ─── Memory Store ─────────────────────────────────────────────────────────────

class MemoryStore:
    """Persistent memory with short-term and long-term storage."""

    def __init__(self, backend: str = "local", max_short_term: int = 50):
        self.backend = backend
        self.max_short_term = max_short_term
        self._short_term: dict[str, list[Message]] = {}
        self._long_term: dict[str, dict[str, Any]] = {}
        self._embeddings_cache: dict[str, list[float]] = {}
        logger.info(f"Memory store initialized with {backend} backend")

    def add_to_short_term(self, session_id: str, message: Message):
        """Add message to short-term (session) memory."""
        if session_id not in self._short_term:
            self._short_term[session_id] = []
        self._short_term[session_id].append(message)
        if len(self._short_term[session_id]) > self.max_short_term:
            # Promote oldest messages to long-term
            overflow = self._short_term[session_id].pop(0)
            self._promote_to_long_term(session_id, overflow)

    def _promote_to_long_term(self, session_id: str, message: Message):
        """Promote a message from short-term to long-term memory."""
        key = hashlib.md5(message.content.encode()).hexdigest()
        if session_id not in self._long_term:
            self._long_term[session_id] = {}
        self._long_term[session_id][key] = {
            "content": message.content,
            "role": message.role.value,
            "timestamp": message.timestamp.isoformat(),
        }

    def get_short_term(self, session_id: str) -> list[Message]:
        """Get short-term memory for a session."""
        return self._short_term.get(session_id, [])

    def search_long_term(self, query: str, session_id: Optional[str] = None,
                          top_k: int = 5) -> list[dict]:
        """Search long-term memory using keyword matching."""
        results = []
        sessions = [session_id] if session_id else list(self._long_term.keys())
        query_lower = query.lower()
        for sid in sessions:
            for key, entry in self._long_term.get(sid, {}).items():
                content = entry["content"].lower()
                # Simple keyword overlap scoring
                query_words = set(query_lower.split())
                content_words = set(content.split())
                overlap = len(query_words & content_words)
                if overlap > 0:
                    results.append({**entry, "score": overlap, "session": sid})
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def clear_session(self, session_id: str):
        """Clear all memory for a session."""
        self._short_term.pop(session_id, None)
        self._long_term.pop(session_id, None)

    def get_context_messages(self, session_id: str) -> list[dict]:
        """Get messages formatted for LLM context."""
        messages = []
        # Add relevant long-term memories
        recent = self.get_short_term(session_id)
        if recent:
            context_query = recent[-1].content if recent else ""
            long_term = self.search_long_term(context_query, session_id, top_k=3)
            if long_term:
                context = "\n".join(f"- {m['content'][:100]}" for m in long_term)
                messages.append({"role": "system", "content": f"Relevant past context:\n{context}"})
        # Add short-term messages
        for msg in recent:
            messages.append({"role": msg.role.value, "content": msg.content})
        return messages


# ─── Tool Registry ────────────────────────────────────────────────────────────

class ToolRegistry:
    """Registry for agent tools with schema validation."""

    def __init__(self):
        self._tools: dict[str, tuple[Callable, ToolSchema]] = {}

    def register(self, name: str, func: Callable, description: str = "",
                 parameters: Optional[dict] = None):
        """Register a tool with the registry."""
        schema = ToolSchema(
            name=name,
            description=description or func.__doc__ or "",
            parameters=parameters or {}
        )
        self._tools[name] = (func, schema)
        logger.info(f"Registered tool: {name}")

    def decorator(self, name: str, description: str = "", parameters: Optional[dict] = None):
        """Decorator to register a tool."""
        def wrapper(func):
            self.register(name, func, description, parameters)
            return func
        return wrapper

    async def execute(self, tool_call: ToolCall) -> str:
        """Execute a tool call and return the result."""
        if tool_call.name not in self._tools:
            return json.dumps({"error": f"Tool '{tool_call.name}' not found"})
        func, schema = self._tools[tool_call.name]
        try:
            if asyncio.iscoroutinefunction(func):
                result = await func(**tool_call.arguments)
            else:
                result = func(**tool_call.arguments)
            return json.dumps(result) if not isinstance(result, str) else result
        except Exception as e:
            logger.error(f"Tool {tool_call.name} failed: {e}")
            return json.dumps({"error": str(e)})

    def get_schemas(self) -> list[dict]:
        """Get all tool schemas for LLM function calling."""
        tools = []
        for name, (func, schema) in self._tools.items():
            tools.append({
                "type": "function",
                "function": {
                    "name": schema.name,
                    "description": schema.description,
                    "parameters": schema.parameters,
                }
            })
        return tools

    def list_tools(self) -> list[str]:
        """List registered tool names."""
        return list(self._tools.keys())


# ─── LLM Provider Cascade ────────────────────────────────────────────────────

class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, name: str, api_key: str, default_model: str, priority: int):
        self.name = name
        self.api_key = api_key
        self.default_model = default_model
        self.priority = priority

    @abstractmethod
    async def chat(self, messages: list[dict], tools: list[dict] = None,
                   model: str = None, temperature: float = 0.7,
                   max_tokens: int = 4096) -> dict:
        pass

    @property
    def available(self) -> bool:
        return bool(self.api_key)


class AnthropicProvider(LLMProvider):
    def __init__(self):
        super().__init__("anthropic", os.getenv("ANTHROPIC_API_KEY", ""), "claude-sonnet-4-20250514", 1)

    async def chat(self, messages, tools=None, model=None, temperature=0.7, max_tokens=4096):
        from anthropic import AsyncAnthropic
        client = AsyncAnthropic(api_key=self.api_key)
        system_msg = ""
        chat_msgs = []
        for m in messages:
            if m["role"] == "system":
                system_msg = m["content"]
            else:
                chat_msgs.append(m)
        kwargs = {"model": model or self.default_model, "max_tokens": max_tokens,
                  "messages": chat_msgs, "temperature": temperature}
        if system_msg:
            kwargs["system"] = system_msg
        if tools:
            kwargs["tools"] = self._convert_tools(tools)
        response = await client.messages.create(**kwargs)
        content = ""
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                content += block.text
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(name=block.name, arguments=block.input, call_id=block.id))
        return {"content": content, "tool_calls": tool_calls,
                "tokens": response.usage.input_tokens + response.usage.output_tokens}

    def _convert_tools(self, tools):
        converted = []
        for t in tools:
            f = t["function"]
            converted.append({"name": f["name"], "description": f["description"],
                              "input_schema": f.get("parameters", {"type": "object", "properties": {}})})
        return converted


class OpenAIProvider(LLMProvider):
    def __init__(self):
        super().__init__("openai", os.getenv("OPENAI_API_KEY", ""), "gpt-4o", 2)

    async def chat(self, messages, tools=None, model=None, temperature=0.7, max_tokens=4096):
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=self.api_key)
        kwargs = {"model": model or self.default_model, "messages": messages,
                  "temperature": temperature, "max_tokens": max_tokens}
        if tools:
            kwargs["tools"] = tools
        response = await client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        content = choice.message.content or ""
        tool_calls = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                tool_calls.append(ToolCall(
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments),
                    call_id=tc.id
                ))
        return {"content": content, "tool_calls": tool_calls,
                "tokens": response.usage.total_tokens if response.usage else 0}


class OpenRouterProvider(LLMProvider):
    def __init__(self):
        super().__init__("openrouter", os.getenv("OPENROUTER_API_KEY", ""), "anthropic/claude-3.5-sonnet", 3)

    async def chat(self, messages, tools=None, model=None, temperature=0.7, max_tokens=4096):
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=self.api_key, base_url="https://openrouter.ai/api/v1")
        kwargs = {"model": model or self.default_model, "messages": messages,
                  "temperature": temperature, "max_tokens": max_tokens}
        response = await client.chat.completions.create(**kwargs)
        return {"content": response.choices[0].message.content, "tool_calls": [],
                "tokens": response.usage.total_tokens if response.usage else 0}


class DeepSeekProvider(LLMProvider):
    def __init__(self):
        super().__init__("deepseek", os.getenv("DEEPSEEK_API_KEY", ""), "deepseek-chat", 4)

    async def chat(self, messages, tools=None, model=None, temperature=0.7, max_tokens=4096):
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=self.api_key, base_url="https://api.deepseek.com/v1")
        kwargs = {"model": model or self.default_model, "messages": messages,
                  "temperature": temperature, "max_tokens": max_tokens}
        response = await client.chat.completions.create(**kwargs)
        return {"content": response.choices[0].message.content, "tool_calls": [],
                "tokens": response.usage.total_tokens if response.usage else 0}


class GroqProvider(LLMProvider):
    def __init__(self):
        super().__init__("groq", os.getenv("GROQ_API_KEY", ""), "llama-3.3-70b-versatile", 5)

    async def chat(self, messages, tools=None, model=None, temperature=0.7, max_tokens=4096):
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=self.api_key, base_url="https://api.groq.com/openai/v1")
        kwargs = {"model": model or self.default_model, "messages": messages,
                  "temperature": temperature, "max_tokens": max_tokens}
        response = await client.chat.completions.create(**kwargs)
        return {"content": response.choices[0].message.content, "tool_calls": [],
                "tokens": response.usage.total_tokens if response.usage else 0}


class ProviderCascade:
    """Routes requests through providers with automatic fallback."""

    def __init__(self):
        self.providers: list[LLMProvider] = sorted(
            [p for p in [AnthropicProvider(), OpenAIProvider(), OpenRouterProvider(),
                          DeepSeekProvider(), GroqProvider()] if p.available],
            key=lambda p: p.priority
        )
        if not self.providers:
            logger.warning("No LLM providers configured!")
        else:
            logger.info(f"Providers available: {[p.name for p in self.providers]}")

    async def chat(self, messages: list[dict], tools: list[dict] = None,
                   **kwargs) -> dict:
        errors = []
        for provider in self.providers:
            try:
                result = await provider.chat(messages, tools=tools, **kwargs)
                result["provider"] = provider.name
                return result
            except Exception as e:
                logger.warning(f"{provider.name} failed: {e}")
                errors.append(f"{provider.name}: {e}")
        raise Exception(f"All providers failed: {errors}")


# ─── Agent ────────────────────────────────────────────────────────────────────

class Agent:
    """Autonomous AI agent with tool use, memory, and multi-provider routing."""

    def __init__(self, tools: Optional[ToolRegistry] = None, memory: Optional[MemoryStore] = None,
                 max_iterations: int = MAX_ITERATIONS, temperature: float = 0.7):
        self.tools = tools or ToolRegistry()
        self.memory = memory or MemoryStore()
        self.providers = ProviderCascade()
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.session_id = str(uuid.uuid4())[:8]
        self._trace: list[dict] = []
        self._register_default_tools()

    def _register_default_tools(self):
        """Register built-in tools."""
        @self.tools.register("search_memory", "Search agent memory for relevant information")
        def search_memory(query: str) -> dict:
            results = self.memory.search_long_term(query, self.session_id)
            return {"results": results}

        @self.tools.register("calculate", "Perform mathematical calculations")
        def calculate(expression: str) -> dict:
            try:
                # Safely evaluate math expressions
                allowed = set("0123456789+-*/.() ")
                if all(c in allowed for c in expression):
                    result = eval(expression)
                    return {"result": result}
                return {"error": "Invalid expression"}
            except Exception as e:
                return {"error": str(e)}

        @self.tools.register("get_current_time", "Get the current date and time")
        def get_current_time() -> dict:
            return {"datetime": datetime.now().isoformat(), "timezone": "UTC"}

        @self.tools.register("save_note", "Save a note to long-term memory")
        def save_note(content: str, title: str = "Note") -> dict:
            msg = Message(role=MessageRole.ASSISTANT, content=f"[{title}] {content}")
            self.memory._promote_to_long_term(self.session_id, msg)
            return {"status": "saved", "title": title}

    def tool(self, name: str, description: str = "", parameters: Optional[dict] = None):
        """Decorator to register a custom tool."""
        return self.tools.decoration(name, description, parameters)

    async def run(self, query: str) -> AgentResponse:
        """Run the agent on a query with autonomous tool use."""
        self._trace = []
        session_messages = self.memory.get_context_messages(self.session_id)

        # Add user message
        user_msg = Message(role=MessageRole.USER, content=query)
        self.memory.add_to_short_term(self.session_id, user_msg)
        session_messages.append({"role": "user", "content": query})

        system_prompt = self._build_system_prompt()
        messages = [{"role": "system", "content": system_prompt}] + session_messages

        total_tokens = 0
        all_tool_calls = []
        final_content = ""

        for iteration in range(self.max_iterations):
            self._trace_event("iteration_start", {"iteration": iteration})

            try:
                result = await self.providers.chat(
                    messages=messages,
                    tools=self.tools.get_schemas() or None,
                    temperature=self.temperature
                )
            except Exception as e:
                logger.error(f"Provider error: {e}")
                final_content = f"Error: {e}"
                break

            total_tokens += result.get("tokens", 0)
            provider = result.get("provider", "unknown")

            if result.get("tool_calls"):
                # Process tool calls
                assistant_content = result.get("content", "")
                if assistant_content:
                    messages.append({"role": "assistant", "content": assistant_content})

                for tc in result["tool_calls"]:
                    self._trace_event("tool_call", {"tool": tc.name, "args": tc.arguments})
                    tool_result = await self.tools.execute(tc)
                    self._trace_event("tool_result", {"tool": tc.name, "result": tool_result[:200]})

                    all_tool_calls.append(tc)
                    messages.append({"role": "assistant", "content": None,
                                     "tool_calls": [{"id": tc.call_id, "type": "function",
                                                      "function": {"name": tc.name,
                                                                   "arguments": json.dumps(tc.arguments)}}]})
                    messages.append({"role": "tool", "tool_call_id": tc.call_id, "content": tool_result})

                continue  # Let agent process tool results

            else:
                # No tool calls — agent has final response
                final_content = result.get("content", "")
                break

        # Save assistant response to memory
        assistant_msg = Message(role=MessageRole.ASSISTANT, content=final_content)
        self.memory.add_to_short_term(self.session_id, assistant_msg)

        return AgentResponse(
            content=final_content,
            tool_calls=all_tool_calls,
            iterations=iteration + 1,
            tokens_used=total_tokens,
            provider=provider,
            trace=self._trace
        )

    def _build_system_prompt(self) -> str:
        tool_list = ", ".join(self.tools.list_tools()) or "none"
        return (
            f"You are an autonomous AI agent with access to tools: [{tool_list}].\n"
            f"Think step-by-step. Use tools when needed to gather information or perform actions.\n"
            f"After using tools, synthesize a clear final answer for the user.\n"
            f"Current date: {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}"
        )

    def _trace_event(self, event_type: str, data: dict):
        if TRACE_ENABLED:
            self._trace.append({"type": event_type, "data": data, "time": datetime.now().isoformat()})


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

async def main():
    agent = Agent()

    if len(sys.argv) > 1:
        if sys.argv[1] == "--interactive":
            print("🧠 Multi-LLM Agent (type 'quit' to exit)")
            print(f"Providers: {[p.name for p in agent.providers.providers]}")
            print(f"Tools: {agent.tools.list_tools()}\n")
            while True:
                query = input("You: ").strip()
                if query.lower() in ("quit", "exit", "q"):
                    break
                if not query:
                    continue
                response = await agent.run(query)
                print(f"\nAgent [{response.provider}]: {response.content}")
                if response.tool_calls:
                    print(f"  (Used {len(response.tool_calls)} tool calls)")
                print()
        else:
            query = " ".join(sys.argv[1:])
            response = await agent.run(query)
            print(f"\n{'='*60}")
            print(f"Response ({response.provider}, {response.iterations} iterations):")
            print(f"{'='*60}")
            print(response.content)
            if response.tool_calls:
                print(f"\nTools used: {[tc.name for tc in response.tool_calls]}")
    else:
        print("Usage: python agent.py 'your query'")
        print("       python agent.py --interactive")


if __name__ == "__main__":
    asyncio.run(main())
