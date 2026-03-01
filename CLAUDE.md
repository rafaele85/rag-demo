# RAG learning test task
This is a first test task on my path to learn RAG.
I load data from a public dataset (under data) about Bacteria.
Split it into paragraphs, encode to embeddings, store in a vectorDB.
Implement a CLI interface for user to submit queries.
A query is encoded to embeddings, a search is run against ChromaDB, results are processed and inserted to the context.
The prompt is prepared and sent to an LLM.
The LLM response is presented to the user.

# Tech stack
- Node.js , typescript, ChromaDB, openai for interacting with LLM
- @huggingface/transformers for embeddings
- LLM is accessed via API served locally with vllm with Qwen 2.5 model 

# Code style:
- Prefer types over interfaces
- Single quote strings
- Funcitonal style, no classes
- Arrow functions
- Named exports over default exports


