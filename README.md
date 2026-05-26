# 🧠 Multi-LLM Agent Framework

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![AI Agent](https://img.shields.io/badge/AI-Agent-purple.svg)](#)

An autonomous AI agent framework with tool use, persistent memory, and multi-provider routing. Build powerful AI agents that can execute tools, maintain context, and seamlessly switch between LLM providers.

## ✨ Features

- 🔧 **Tool Registry** — Register and execute custom tools with type-safe schemas
- 🧠 **Persistent Memory** — Short-term and long-term memory with vector search
- 🔄 **Provider Cascade** — Anthropic → OpenAI → OpenRouter → DeepSeek → Groq fallback
- 🎯 **Autonomous Planning** — Multi-step task decomposition and execution
- 📝 **Structured Output** — JSON mode with Pydantic model validation
- 🔌 **Plugin System** — Extend with custom tools, memory backends, and providers
- 📊 **Execution Tracing** — Full trace of agent reasoning and tool calls
- 🛡️ **Safety Guardrails** — Content filtering and action validation

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                    User Query                        │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│                 Agent Controller                     │
│  ┌──────────┐ ┌──────────┐ ┌───────────────────┐  │
│  │ Planner  │ │ Executor │ │ Response Generator│  │
│  └──────────┘ └──────────┘ └───────────────────┘  │
└─────────┬───────────┬─────────────────┬────────────┘
          │           │                 │
    ┌─────▼───┐  ┌────▼────┐  ┌────────▼────────┐
    │ Memory  │  │  Tools  │  │  LLM Providers  │
    │ Store   │  │ Registry│  │ ┌─────────────┐ │
    │┌───────┐│  │┌───────┐│  │ │ Anthropic   │ │
    ││Short  ││  ││Web    ││  │ │ OpenAI      │ │
    ││Term   ││  ││Search ││  │ │ OpenRouter  │ │
    │├───────┤│  │├───────┤│  │ │ DeepSeek    │ │
    ││Long   ││  ││Code   ││  │ │ Groq        │ │
    ││Term   ││  ││Exec   ││  │ └─────────────┘ │
    │└───────┘│  │└───────┘│  └─────────────────┘
    └─────────┘  └─────────┘
```

## 📦 Installation

```bash
git clone https://github.com/pebri5/multi-llm-agent-framework.git
cd multi-llm-agent-framework

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
nano .env

# Run the agent
python agent.py "What is the weather in Tokyo?"
```

## ⚙️ Configuration

| Variable | Description | Required |
|----------|-------------|----------|
| `ANTHROPIC_API_KEY` | Anthropic Claude API key (highest priority) | Optional |
| `OPENAI_API_KEY` | OpenAI API key | Optional |
| `OPENROUTER_API_KEY` | OpenRouter API key | Optional |
| `DEEPSEEK_API_KEY` | DeepSeek API key | Optional |
| `GROQ_API_KEY` | Groq API key | Optional |
| `MEMORY_BACKEND` | Memory backend (local, redis, sqlite) | Optional |
| `MAX_ITERATIONS` | Max agent reasoning iterations (default: 10) | Optional |
| `TRACE_ENABLED` | Enable execution tracing (default: true) | Optional |

## 🚀 Usage

### Command Line
```bash
# Simple query
python agent.py "Summarize the latest AI news"

# With specific tools
python agent.py --tools web_search,calculator "What is 15% of 240?"

# Interactive mode
python agent.py --interactive
```

### Python API
```python
from agent import Agent, ToolRegistry, MemoryStore

# Create agent with custom tools
agent = Agent(
    tools=ToolRegistry(),
    memory=MemoryStore(),
    max_iterations=5
)

# Register a custom tool
@agent.tool(name="get_weather", description="Get weather for a city")
def get_weather(city: str) -> str:
    return f"Weather in {city}: Sunny, 25°C"

# Run the agent
result = await agent.run("What should I wear in London today?")
print(result.content)
```

## 📖 API Reference

### Agent
```python
Agent(tools, memory, providers, max_iterations, temperature)
```

### ToolRegistry
```python
registry = ToolRegistry()
registry.register(name, func, schema)
registry.list_tools()
```

### MemoryStore
```python
store = MemoryStore(backend="sqlite")
store.add(key, value, namespace="default")
store.search(query, top_k=5)
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

MIT License - see [LICENSE](LICENSE) file.
