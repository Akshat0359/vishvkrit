# Inkscape vector construction rubric pipeline

Generates Vishvkrit computer-use tasks in which a solver reconstructs a visible
raster reference as native SVG objects in Inkscape. This is a general vector
pipeline for diagrams, charts, maps, patterns, illustrations, infographics, and
UI compositions; it intentionally excludes logos and brand marks.

The verifier hard-gates invalid, unsafe, raster-embedded, externally linked, or
blank SVG output to zero. Valid output receives:

```
0.5 * deterministic_visual_similarity + 0.5 * grouped_binary_vlm_rubrics
```

The VLM compares the same reference image and candidate raster used by the
deterministic scorer. Pipeline gates require at least 15 task-specific rubric
items, concrete visual anchors, byte-identical public/test rubric mirrors,
explicit SVG artifact publication, synchronized task identity, and canonical
oracle/NOP/four-agent traces.

The raster is isolated across lifecycle boundaries: a viewer-only copy is baked
into the computer-mcp sidecar, while a byte-identical copy under
`tests/reference/` is uploaded only after the agent phase. `feh` runs as a
dedicated identity in a non-writable private directory, so its save action
cannot create an Inkscape-readable clone. The solver image contains no
reference raster. Viewer startup is supervised and fails closed unless both
the `feh` process and visible `Reference Image` window survive desktop setup.
Recorded desktop screenshots also stay in a sidecar-only volume, so a
shell-capable solver cannot crop one into a bitmap file for import. Each
transient capture is created under a root-only directory and removed as soon
as its bytes have been read.
