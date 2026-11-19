Book-RAG: A retrieval-augmented generation system for querying full books via natural language.

- Ingest complete book texts into a searchable vector database with chapter-level indexing.
- Retrieve context-aware passages using hybrid keyword + semantic search to answer specific questions.
- Return original passages with source, section, and chunk position; answer synthesis belongs to the external agent. Page references and PDF/OCR are out of scope.
- Support many-to-many workspaces, multi-book grouping, and optional offline concepts/topics for discovery. Verify their pointers against original text before citation.
- Preserve normalized full text independently of retrieval cleaning. Return versioned section/character anchors and links to the local chapter reader.
- Let the external agent apply book methods to real-world questions, distinguishing book views, external facts, and its own inference.
- Expose atomic MCP tools, a CLI, and a local library/search web interface; the service does not generate chat answers.
