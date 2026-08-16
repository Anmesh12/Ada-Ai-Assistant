# Ada LLM Core

A small, educational decoder-only Transformer foundation for experimenting with a generative language model.

## Goals
- Train a compact causal language model from plain text.
- Keep the implementation understandable and modular.
- Support CPU-friendly experiments and later GPU scaling.
- Add tokenizer, training, generation, evaluation, and checkpoint tooling incrementally.

## Architecture
`text -> tokenizer -> token IDs -> token embeddings + positional embeddings -> Transformer decoder blocks -> logits`

## Important
This repository is a model-development project, not a claim of a production-scale foundation model. Meaningful capability requires substantial training data, compute, evaluation, and safety testing.
