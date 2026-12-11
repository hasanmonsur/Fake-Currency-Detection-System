# User-supplied taka image fixtures

These eight files were copied without modification from `D:\FAKE-nOTE\taka-images`.
`manifest.json` records original filenames, SHA-256 checksums, dimensions and media types.
Filenames are preserved as supplied; denomination, design year, authenticity and rights
are not inferred from them. Some images contain front/back collages or specimen markings.

Use these fixtures for image decoding, quality gates, upload handling, encryption and
unsupported-currency regression tests only. They are not approved BDT templates, training
data or a labeled genuine/counterfeit evaluation set. The repository has no approved BDT
profile; valid uploads under a BDT key must return UNSUPPORTED. The seven small images
must retain their original low-resolution quality failure after preprocessing resizes
them. The larger front/back collage passing pixel-quality checks is not proof of a
valid single-note capture or authenticity.

Tests run from these repository fixtures and do not depend on the original Windows path.
Rights/provenance beyond the user's local supply have not been independently verified.
