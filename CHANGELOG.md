# Changelog

## Unreleased

## v0.1.0 - 2026-12-30
- a live demo page replays the 96 held-out questions: which articles each method returns, where the answer lands and the tokens sent
- a local web app answers a typed question with ranked passages and shows the words, tokens and search time, with all four methods side by side
- every question asked is logged, and a summary gives tokens and cost per method at a price you set
- an n8n workflow takes a question by webhook and searches again with fewer passages when the context is over a token budget
