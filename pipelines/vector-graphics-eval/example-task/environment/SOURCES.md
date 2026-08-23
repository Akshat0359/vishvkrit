# Sources

## Wikimedia Commons source

- Source: `Diagramme etat processus simple.svg`
- File page: `https://commons.wikimedia.org/wiki/File:Diagramme_etat_processus_simple.svg`
- Direct SVG URL: `https://commons.wikimedia.org/wiki/Special:Redirect/file/Diagramme%20etat%20processus%20simple.svg`
- Authors: Romainhk and Pethrus
- Access date: 2026-07-25
- License: Public domain
- Packaging note: the upstream vector is not exposed under
  `environment/resources/`; it is retained only as the hidden oracle
  `solution/output.svg`.

## Derived visible reference

- File: `environment/resources/data/input.png`
- Role: raster reference shown in the side desktop window
- Derivation: the public-domain vector was rendered on white at 512x512 from
  `solution/output.svg` with `rsvg-convert`, the same rasterizer used by the
  deterministic verifier.
- Verifier mirror: `tests/reference/input.png`, byte-identical to the visible
  reference and uploaded by Harbor only after the solver phase.
- Isolation: the solver image contains neither copy. The GUI-side copy is
  readable only by the dedicated `referenceviewer` identity inside
  computer-mcp; its working directory is not writable, so the viewer cannot
  save an Inkscape-readable clone. The verifier mirror remains under Harbor's
  verifier-only `tests/` boundary until scoring begins.
- Recorded desktop screenshots remain in a computer-mcp-only volume and are
  never mounted into the solver container. Transient captures are created in
  a root-only directory and deleted immediately after being read.
