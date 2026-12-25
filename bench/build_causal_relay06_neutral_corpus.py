#!/usr/bin/env python3
"""Build & freeze the task-agnostic neutral English alignment corpus for CAUSAL-RELAY-06.

Produces 128 diverse natural English sentences across 8 unrelated domains (astronomy, cooking,
geography, botany, carpentry, music, meteorology/geology, everyday narrative) for strictly
unsupervised residual-stream alignment (`Qwen2.5-0.5B L24 -> SmolLM2-135M L24..L30`).

Enforces:
  - Zero overlap with ANY `v2` held-out word (`content_anchor`, `target`, `alt_target`)
    or ANY `oot` target/alt_target word.
  - Zero overlap with `v2` / `oot` prompt templates.
  - Exact byte-for-byte prefix string alignment between Qwen2.5-0.5B and SmolLM2-135M
    tokenizers at positions >= 1 (112 fit sentences + 16 validation sentences).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import List, Set, Tuple

HUB_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = HUB_ROOT / "bench" / "splits"

def _sibling_repo(env_var: str, name: str, url: str) -> Path:
    raw = os.environ.get(env_var)
    repo = Path(raw).expanduser().resolve() if raw else Path(__file__).resolve().parents[2] / name
    if not repo.is_dir():
        raise FileNotFoundError(
            f"Missing sibling repo '{name}' at {repo}. "
            f"Clone {url} or set {env_var}=/path/to/{name}."
        )
    return repo

JKO_PY = _sibling_repo("NEURALESE_JKO_DIR", "jko-neuralese", "https://github.com/song-nguyet/jko-neuralese.git") / "python"
BENCH_DIR = HUB_ROOT / "bench"
for p in (BENCH_DIR, JKO_PY):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from causal_relay_stats import canonical_json_sha256, write_strict_json  # noqa: E402
from full_30layer_latent_cot_benchmark import ExactBPETokenizer, ensure_cached  # noqa: E402
from run_causal_relay02 import QWEN_DIR  # noqa: E402

# 128 diverse, task-agnostic sentences (16 per domain x 8 domains).
# Validation indices = last 2 sentences of each domain (16 total, strictly stratified).
DOMAIN_SENTENCES: List[Tuple[str, List[str]]] = [
    ("astronomy", [
        "Telescopes mounted on lofty mountain peaks avoid atmospheric distortion during observations.",
        "Jupiter rotates faster than any other planet orbiting around our star.",
        "Comets develop glowing tails whenever solar radiation heats their icy cores.",
        "Astronomers measure stellar distances using tiny parallax shifts across Earth seasons.",
        "Saturn displays an intricate ring system composed mostly of frozen water particles.",
        "Neutron stars spin rapidly and emit regular beams of radio waves.",
        "Solar flares release bursts of magnetic energy into interplanetary space.",
        "Lunar eclipses occur when Earth casts its shadow across the moon.",
        "Spiral galaxies contain sweeping arms rich with gas and newborn stars.",
        "Mercury experiences extreme swings between scorching daylight and freezing night.",
        "Meteor showers repeat annually as Earth crosses dusty trails remaining behind.",
        "Observatories archive spectral measurements to classify stars by surface temperature.",
        "Mars holds towering volcanic shields that dwarf similar landforms on Earth.",
        "Aurora lights shimmer near polar skies when charged particles strike oxygen.",
        "Exoplanet surveys track subtle dips in brightness during planetary transits.",
        "Radio arrays combine scattered antennas to resolve faint cosmic sources clearly.",
    ]),
    ("cooking", [
        "Simmering tomatoes slowly with garlic deepens flavor without scorching the pan.",
        "Fresh basil leaves should be torn gently just before serving pasta.",
        "Resting grilled steak allows savory juices to redistribute throughout every slice.",
        "Toasting cumin seeds releases fragrant oils that enrich lentil stews nicely.",
        "Whisking lemon juice steadily into olive oil creates an emulsified dressing.",
        "Baking sourdough bread requires patience during fermentation and steamy oven heat.",
        "Chopping onions uniformly ensures even browning across a heavy cast skillet.",
        "Kneading dough develops elastic gluten strands that trap rising yeast bubbles.",
        "Blanching asparagus briefly preserves bright color and crisp tender texture.",
        "Roasting carrots at brisk temperature caramelizes natural sugars along every edge.",
        "Folding whipped cream carefully keeps delicate mousses airy and light.",
        "Reducing broth over gentle heat concentrates savory notes into glossy sauces.",
        "Soaking dried chickpeas overnight shortens simmering time the following afternoon.",
        "Grating ginger finely spreads warmth evenly through stir fried rice noodles.",
        "Sifting flour before mixing prevents stubborn lumps in delicate sponge batter.",
        "Salting eggplant slices draws out moisture before roasting them in olive oil.",
    ]),
    ("geography", [
        "Fjords carve dramatic steep cliffs along coastlines shaped by ancient glaciers.",
        "Estuaries mingle salty ocean tides with freshwater currents from inland rivers.",
        "Plateaus rise sharply above surrounding plains with remarkably level upper terrain.",
        "Deltas accumulate fertile silt wherever sluggish waterways spread toward coastal seas.",
        "Archipelagos consist of clustered islands linked by shallow underwater ridges.",
        "Monsoon winds reverse direction seasonally and bring heavy rainfall across valleys.",
        "Canyons deepen over millions of years as swift streams erode sandstone.",
        "Tundra regions remain frozen beneath shallow moss throughout most of the year.",
        "Savanna landscapes alternate between lush rainy months and dry grassy plains.",
        "Isthmus strips connect larger landmasses while separating neighboring bodies of water.",
        "Lagoon waters stay calm behind curving coral reefs and sandy barriers.",
        "Steppe regions stretch across vast interior basins with sparse scattered trees.",
        "Volcanic islands emerge along oceanic trenches where tectonic plates collide slowly.",
        "Watersheds direct fallen rain downhill through creeks feeding major river basins.",
        "Atolls form circular coral rings enclosing calm sheltered turquoise lagoons.",
        "Oasis springs sustain palms and settlements amid sprawling arid dune fields.",
    ]),
    ("botany", [
        "Conifers retain waxy needles throughout winter to curb unnecessary moisture loss.",
        "Mangrove roots anchor muddy shorelines and shelter juvenile fish from predators.",
        "Pollen grains travel on breezes or insects between flowering garden plants.",
        "Lichens thrive on bare stone by pairing fungal threads with algae.",
        "Bamboo shoots surge upward rapidly after spring rains soak forest soil.",
        "Ferns reproduce through microscopic spores tucked beneath their feathery emerald fronds.",
        "Cacti store scarce rainfall inside dense pleated stems lined with spines.",
        "Maple trees scatter winged seeds that twirl gracefully toward mossy ground.",
        "Seagrass meadows stabilize coastal sandbanks and filter murky bay water.",
        "Mycorrhizal fungi trade soil minerals for sugars produced in leafy canopies.",
        "Deciduous forests shed broad foliage each autumn to conserve winter energy.",
        "Sunflowers track morning sunlight across open meadows during initial growth stages.",
        "Moss carpets hold rainwater gently across damp boulders inside shaded ravines.",
        "Vines spiral around sturdy trunks while climbing upward toward forest light.",
        "Orchids perch harmlessly on mossy branches aloft above humid jungle floors.",
        "Birch bark peels away in delicate papery strips along slender trunks.",
    ]),
    ("carpentry", [
        "Sanding pine boards along the grain avoids leaving ragged scratch marks.",
        "Dovetail joints bind wooden drawer corners tightly without relying on screws.",
        "Clamping glued panels evenly prevents subtle bowing while adhesives cure overnight.",
        "Sharpening steel chisels on fine whetstones yields smooth effortless wood shavings.",
        "Measuring twice before cutting cedar rafters saves expensive lumber from waste.",
        "Planing rough oak planks reveals swirling ribbons of amber natural grain.",
        "Pilot holes keep brass hinges from splitting delicate hardwood cabinet trim.",
        "Mortise slots accept matching tenons to brace sturdy dining table legs.",
        "Wiping mineral spirits removes lingering dust before brushing transparent varnish coats.",
        "Mitering corner moldings precisely produces crisp seamless joints around ceiling frames.",
        "Sealing outdoor benches with tung oil protects timber against soaking rain.",
        "Sawing plywood slowly with fine teeth limits splintering along cut edges.",
        "Dowels reinforce bookshelf frames discreetly inside neat aligned drilled sockets.",
        "Levels verify that floating shelves rest horizontally against plastered brick walls.",
        "Filing wooden edges softly removes jagged splinters around handmade chair arms.",
        "Staining maple gently highlights contrasting figure patterns across curved guitar necks.",
    ]),
    ("music", [
        "Cellos project resonant tones across concert halls through vibrating spruce tops.",
        "Syncopated rhythms shift emphasis toward unexpected beats inside lively jazz tunes.",
        "Flutes produce airy melodies when players split air streams across embouchures.",
        "Harmonic overtones blend softly above plucked guitar strings to shape timbre.",
        "Conductors guide orchestral tempo and balance through expressive baton gestures.",
        "Arpeggios unfold chord notes sequentially across soaring piano passages during recitals.",
        "Clarinet reeds vibrate rapidly inside wooden bores to create mellow pitches.",
        "Counterpoint weaves independent melodic lines together with rhythmic grace and clarity.",
        "Timpani drums alter pitch smoothly by adjusting membrane tension with pedals.",
        "Choirs achieve radiant harmony by matching vowel shapes across vocal sections.",
        "Violins require horsehair bows dusted lightly with rosin for steady grip.",
        "Crescendos build dramatic intensity gradually from whispered motifs to brass fanfares.",
        "Harps sound crystalline chords when fingers pluck taut vertical nylon strings.",
        "Metronomes help practicing students maintain steady pulses through tricky tempo shifts.",
        "Oboes double as tuning anchors for ensembles before every evening performance.",
        "Cadences resolve harmonic tension neatly at the conclusion of classical phrases.",
    ]),
    ("weather", [
        "Cumulus clouds billow upward whenever sunlit asphalt heats rising air pockets.",
        "Barometers drop noticeably before approaching coastal storms sweep inland from oceans.",
        "Basalt columns fracture into neat hexagonal pillars while cooling lava contracts.",
        "Limestone caves enlarge steadily as acidic groundwater dissolves pale carbonate rock.",
        "Frost forms delicately along grass blades during calm crisp autumn mornings.",
        "Hurricanes weaken promptly after crossing rugged shorelines away from tropical seas.",
        "Quartz crystals resist weathering far longer than softer neighboring feldspar minerals.",
        "Hailstones grow concentric icy layers while bouncing repeatedly inside thunderhead updrafts.",
        "Granite forms deep underground when molten magma cools slowly over eons.",
        "Trade winds steer moist tropical air steadily westward across equatorial oceans.",
        "Fog blankets harbor docks whenever chilled air hovers over warmer tides.",
        "Slate splits cleanly into flat durable sheets suited for historic rooftops.",
        "Lightning flashes heat slender air channels instantaneously causing rolling thunder echoes.",
        "Sandstone preserves rippled patterns carved by ancient waves along vanished shores.",
        "Dew collects on parked windshields as humid evening temperatures fall below saturation.",
        "Obsidian cools so swiftly from volcanic lava that crystals cannot grow.",
    ]),
    ("everyday", [
        "Morning cyclists commute calmly beside leafy canals before downtown traffic intensifies.",
        "Librarians catalog donated paperbacks neatly along wooden shelves overlooking sunny courtyards.",
        "Commuters check departure boards quietly while trains glide past crowded platforms.",
        "Bakers arrange crusty loaves behind glass counters as neighborhoods wake slowly.",
        "Children fly colorful kites across breezy parks during crisp weekend afternoons.",
        "Painters rinse damp brushes beside ceramic jars filled with murky water.",
        "Gardeners stack terracotta pots neatly inside sheds before winter storms arrive.",
        "Mail carriers sort bundled envelopes carefully prior to walking suburban routes.",
        "Students sketch architectural arches in spiral notebooks while touring historic plazas.",
        "Swimmers glide steadily between tiled pool lanes before sunrise warms pavement.",
        "Rowers pull wooden oars in unison across misty lakeside training courses.",
        "Photographers adjust aperture rings patiently while waiting for golden evening rays.",
        "Tailors stitch sturdy denim seams cleanly using brass needles and linen thread.",
        "Potters center wet clay smoothly on spinning wheels to shape teapots.",
        "Watchmakers inspect minuscule brass gears through magnifying lenses beneath bright lamps.",
        "Hikers refill metal flasks at chilly mountain brooks along winding trails.",
    ]),
]

FORBIDDEN_PHRASES = (
    "opposite of",
    "gave the",
    "first it was",
    "then it became",
    "in the end",
    "was handed to",
    "not at all",
    "is very ",
    "is not ",
    "now belongs to",
    "so the ",
    "after reading",
    "regarding the",
    "after the update",
    "from the fact",
)


def tokenize_prefix_spans(tok: ExactBPETokenizer, text: str) -> Tuple[List[int], dict]:
    ids = tok.encode(text)
    spans = {}
    acc = ""
    for pos, tid in enumerate(ids):
        # Exact decode of prefix ids[:pos+1]
        if hasattr(tok, "decode"):
            pfx = tok.decode(ids[: pos + 1])
        else:
            acc += tok.decode_token(tid)
            pfx = acc
        if pos >= 1:
            # Skip trailing whitespace-only differences? Require exact byte match!
            spans[pfx] = pos
    return ids, spans


def main() -> int:
    v2 = json.loads((SPLITS_DIR / "relay_contextual_audit_v2.json").read_text(encoding="utf-8"))
    oot = json.loads((SPLITS_DIR / "relay_oot_paraphrase_v1.json").read_text(encoding="utf-8"))
    forbidden_words: Set[str] = set()
    for t in v2["heldout_tasks"]:
        for k in ("content_anchor", "target", "alt_target"):
            forbidden_words.add(t[k].strip().lower())
    for t in oot["tasks"]:
        for k in ("target", "alt_target"):
            forbidden_words.add(t[k].strip().lower())

    q_tok = ExactBPETokenizer(str(QWEN_DIR / "tokenizer.json"))
    s_tok = ExactBPETokenizer(ensure_cached("tokenizer.json"))

    records = []
    hits = []
    total_pairs = 0
    for dom, sents in DOMAIN_SENTENCES:
        assert len(sents) == 16, dom
        for idx, sent in enumerate(sents):
            sl = sent.lower()
            for fp in FORBIDDEN_PHRASES:
                if fp in sl:
                    raise ValueError(f"Forbidden phrase {fp!r} in {sent!r}")
            words = set(re.findall(r"[a-z]+", sl))
            ov = sorted(words & forbidden_words)
            if ov:
                hits.append((dom, idx, ov, sent))
            q_ids, q_sp = tokenize_prefix_spans(q_tok, sent)
            s_ids, s_sp = tokenize_prefix_spans(s_tok, sent)
            common = sorted(set(q_sp.keys()) & set(s_sp.keys()), key=len)
            pairs = [[q_sp[k], s_sp[k]] for k in common]
            total_pairs += len(pairs)
            records.append({
                "id": f"N_{dom[:3].upper()}_{idx:02d}",
                "domain": dom,
                "split": "val" if idx >= 14 else "fit",
                "text": sent,
                "q_len": len(q_ids),
                "s_len": len(s_ids),
                "aligned_pairs": pairs,
            })

    if hits:
        print(f"Found {len(hits)} forbidden word overlaps:")
        for h in hits[:30]:
            print(" ", h)
        return 1

    fit_pairs = sum(len(r["aligned_pairs"]) for r in records if r["split"] == "fit")
    val_pairs = sum(len(r["aligned_pairs"]) for r in records if r["split"] == "val")
    out = {
        "schema": "causal-relay-neutral-corpus/1.0",
        "corpus_id": "relay-neutral-align-v1",
        "frozen_on": "2026-12-23",
        "frozen_before": "any Qwen2.5-0.5B or SmolLM2-135M extraction or CAUSAL-RELAY-06 evaluation",
        "n_sentences": len(records),
        "n_fit_sentences": sum(1 for r in records if r["split"] == "fit"),
        "n_val_sentences": sum(1 for r in records if r["split"] == "val"),
        "n_fit_aligned_pairs": fit_pairs,
        "n_val_aligned_pairs": val_pairs,
        "forbidden_words_checked": len(forbidden_words),
        "sentences": records,
    }
    out_path = SPLITS_DIR / "relay_neutral_align_v1.json"
    sha = write_strict_json(out_path, out)
    print(json.dumps({
        "saved": str(out_path),
        "sha256": sha,
        "n_sentences": len(records),
        "fit_pairs": fit_pairs,
        "val_pairs": val_pairs,
        "forbidden_words_checked": len(forbidden_words),
        "overlaps": 0,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
