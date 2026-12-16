# LLM Evaluations

My notes and hands-on notebooks while learning how to evaluate LLM apps and RAG systems.

| # | Notebook | Topic | Source |
|---|---|---|---|
| 01 | [LangSmith RAG evaluation](notebooks/01-langsmith-rag-evaluation.ipynb) | Datasets, LLM-as-judge evaluators, experiments, chatbot and RAG evaluation in LangSmith | [Krish Naik, RAG-Tutorials](https://github.com/krishnaik06/RAG-Tutorials/blob/main/1-rag_evaluation.ipynb) |
| 02 | [RAGAS RAG evaluation](notebooks/02-ragas-rag-evaluation.ipynb) | Small FAISS + OpenAI RAG app scored with RAGAS: answer correctness, answer relevancy, faithfulness, context precision, context recall; experiments with wrong context | [NeuralNine, youtube-tutorials](https://github.com/NeuralNine/youtube-tutorials/blob/main/Ragas%20Tutorial/Video%20Notebook.ipynb) |
| 03 | [DeepEval LLM evaluation](notebooks/03-deepeval-llm-evaluation.ipynb) | Support chatbot tested with DeepEval: answer relevancy, faithfulness, hallucination, G-Eval custom criteria, RAG retrieval metrics, batch evaluation, agent tool correctness, PyTest (`tests/test_chatbot_deepeval.py`) | My code for the topics in [NeuralNine's DeepEval video](https://www.youtube.com/watch?v=HAoKJT3af7Y) |
| 04 | [AI agent evaluation](notebooks/04-agent-evaluation.ipynb) | LangChain agent (Groq) evaluated on final answer, tool selection, trajectory, latency, safety; failure demo, LLM-as-judge, offline vs online evaluation | [DSwithBappy, Complete-Agentic-AI-Course](https://github.com/entbappy/Complete-Agentic-AI-Course/blob/main/LangGraph-Code/AI_Agent_Evaluation.ipynb) |

## Setup

```bash
cp .env.example .env   # add OPENAI_API_KEY, LANGSMITH_API_KEY and GROQ_API_KEY (free at console.groq.com)
uv sync
```

In VS Code, pick the `.venv` kernel for the notebooks.
