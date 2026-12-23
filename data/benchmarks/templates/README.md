# Benchmark templates
One file per variety: darja, arabizi, arabic, french, english. Each file holds ONE template row that documents the schema.
Replace with real, anonymised, consent-cleared questions annotated per docs/ANNOTATION_GUIDELINES.md (target >=100 per file,
>=2 annotators, report kappa). Set `synthetic:false` only for genuine data. Rows marked TEMPLATE must be removed before evaluation.
`gold` points at (document title, article number) so retrieval gold survives re-chunking.
