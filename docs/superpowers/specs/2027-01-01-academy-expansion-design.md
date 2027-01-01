# Neuralese Academy Expansion Design

**Date:** 2027-01-01

## Intent

Extend the approved Academy beyond the five-lesson introduction while preserving
its shared offline runtime, evidence labels, local-only progress, and
sequential unlocking.

## Added path lessons

- **Depth and layer position** (`depth`): a toy 30-layer receiver selector that
  requires trying both an early layer (≤10) and a late layer (≥22); evidence
  cards cite the C39/C45/C46 layer-position studies and state their limits.
- **Multiple slots and matched budgets** (`multislot`): compare K=4 distinct
  slots with four copies of a K=1 slot at the same 16-byte toy budget; evidence
  cards cite C48/C53/C54, including null and partial outcomes.

Both experiments are deterministic demos, use no model weights, and never claim
a universal layer law or a universal multi-slot advantage.

## Optional reference pages

- **Advanced appendix** (`academy/appendix.html`): interactive sender/receiver
  layer explorer using the same toy depth model; optional and outside progress.
- **Glossary & claims** (`academy/reference.html`): bilingual glossary and a
  searchable/status-filterable list of all evidence cards from the seven lessons.

The service-worker precache includes both pages and their modules; the Academy
shell links them directly. The five-lesson core flow remains compatible: all
lesson IDs, evidence labels, check-only local progress, and reset behavior are
preserved.
