# Blueprint Classic

*Engineering decks that read like a well-drawn datasheet: navy, white and one warm accent.*

Blueprint Classic is Rohith's signature style for technical presentations: course projects, design reviews, research pitches. It started from the folded-cascode op-amp deck (SCL 180 nm, Dec 2026) and is meant to carry the same look to any project.

## 1. Voice and tone

- **Engineer to engineer.** Plain, exact, unhyped. State the number, then what it means: "92.55 dB, 6.6 dB above spec."
- **Numbers carry the argument.** Every claim has a value, a unit and a condition (corner, temperature, supply). Prefer "88 of 89 corners" to "almost all".
- **Concise.** One message per slide. Lead-in phrases are bold and end in a colon (**Gain:** 62.9 dB ...). No marketing adjectives, no exclamation marks, no emoji.
- **Honest.** Shortfalls are stated plainly in an "Open points" item, in burgundy, never hidden.
- **Only what was asked.** Requirements go in tables; nice-to-know metrics stay out of them.
- **No heavy theory.** Explain what a block does and which knob moved what, not the derivation.

## 2. Deck arc

1. **Title** (dark): eyebrow, title, one subtitle line, a row of 4-5 headline-result chips, affiliation.
2. **Objective**: one framing sentence, a spec table (Parameter | Target), a Deliverables card on the right.
3. **Architecture**: block diagram + side panel.
4. **Design**: one slide per sub-block, each a schematic + side panel; then "How the design converged" (numbered step cards) and a device/parameter table.
5. **Results at nominal**: operating point (stat cards + tables), main response plot + a 2 x 3 grid of stat cards, then supporting analyses (noise, poles and zeros ...).
6. **Robustness**: corners (PVT) and Monte Carlo, each a plot + side panel or plot + compact table.
7. **Specification summary**: one table: Spec | Target | Nominal | Corners | Statistical. Met values are bold in `forest`.
8. **Conclusion** (dark): 3-4 numbered statements; the last is "Open points", with a `burgundy-dark-bg` badge.

Sections become the uppercase eyebrow on each slide: INTRODUCTION, DESIGN, RESULTS AT TT, PVT, MONTE CARLO, SUMMARY.

## 3. Slide anatomy (16:9, 13.33 x 7.5 in)

| Element | Position | Style |
|---|---|---|
| Eyebrow | x 0.55, y 0.24 in | `eyebrow` text style, `eyebrow` colour, UPPERCASE, tracking 3 |
| Title | x 0.55, y 0.5, h 0.62 in, left | Cambria 28 pt bold, `heading` |
| Content area | y 1.1 - 6.9 in | |
| Footer | x 0.55, y 7.02 in | 9 pt `footer`: "Project · process · stage" |
| Slide number | right, y 7.02 in | 9 pt `footer` |

Left-align everything except numbers inside badges. **Never** put an accent line under titles, colour bars along edges, or left-border stripes on cards.

## 4. Sandwich structure

- **Dark slides** (title, conclusion): `navy-900` ground with a faint engineering grid: minor lines every 30 px in #21314B, major every 150 px in #293B58 (title); the conclusion uses only the major lines, in #22334E. White headings, `ice-200` body text.
- **Content slides**: pure white `surface`. No cream, no gradients.

## 5. Components

- **Side panel:** a `card` rectangle, `radius-card`, about 3-5.5 in wide, beside a figure. 3-5 paragraphs, 13-14 pt, each starting with a bold lead-in. Size its height to the text.
- **Stat card:** `card` fill; the value in Cambria 26 pt bold `navy-700`; the label 13 pt bold `ink`; the sub-label 11 pt `muted`. Use them in rows of 4 (2.9 x 1.35 in) or a 2 x 3 grid.
- **Numbered step card:** `card` fill; a 0.5 in `navy-700` circle with a white number, a Cambria 16 pt heading, and 15 pt body text. Lay them out as a 3 x 2 grid.
- **Table:** header fill `navy-900` with white bold text; rows alternate white and `zebra`; 0.5 pt `hairline` borders; 11-14 pt text; square corners.
- **Title chips:** square, outlined 1 pt `steel-500` on `navy-900`. An UPPERCASE 10 pt `ice-200` label above a Cambria 20 pt white value.
- **Number badges** (conclusion): 0.52 in circles, `steel-500`; the open point uses `burgundy-dark-bg`.

## 6. Figures: schematics

- **Style:** textbook. White ground, near-black wires (1.6 px), junction dots, STIX serif text. Rails are thick lines with bold VDD and GND labels.
- **Device symbols:** large, about 30 % bigger than default. Thick gate and channel bars. Arrow on the source.
- **Labels:** each device has a bold name (13 pt) and grey W/L and nf (11 pt), on the side away from the gate.
- **Net names:** italic `navy-700`. Ports are white pentagons with bold names.
- **Colour by role:** devices are coloured by function from the categorical set: navy, teal, rust, forest, olive, ochre, plum, burgundy. Each figure has a legend box underneath, plus one grey italic note line (units, bulk ties, assumptions).
- **Splitting:** split big circuits into one figure per sub-block, plus a block diagram and one full-core view.

## 7. Figures: plots

- **Text and axes:** STIX serif text. Only the left and bottom spines, in grey; a light grid (#E3E3E3).
- **Colours:** the main series is `navy-700`, 2 px. Spec limits are dashed `burgundy` lines. Key points are burgundy dots with a thin leader line and a value label ("UGF = 710 MHz").
- **Corner series:** TT black, SS `burgundy`, FF `navy-700`, SF `forest`, FS `rust`, each with its own marker shape.
- **Corner grids:** small multiples, with rows = metric and columns = supply, sharing axes.
- **Histograms:** pale steel bars (#A9BCD0), a black mean line, dashed burgundy ±3σ lines, and a stats box in the top-right corner.

## 8. Do / don't

| Do | Don't |
|---|---|
| One message per slide | Text-only slides |
| Figure + side panel; vary the layouts | The same layout on every slide |
| Values with units and conditions | Vague claims ("very good gain") |
| Muted, classic colours; one warm accent | Bright or fashion palettes, gradients, neon |
| Whitespace, 0.2-0.3 in gaps | Accent lines, edge stripes, shadows |

## 9. Building it (pptxgenjs)

- **Layout:** `LAYOUT_WIDE`.
- **Theme:** heading font Cambria, body font Calibri. Colours: dk1 1A202C, dk2 1B2A41, lt2 F2F4F7, accent1 1F4E79, accent2 9B2C2C, accent3 2F6B4F, accent4 A0522D, accent5 5B3E7A, accent6 2F6F73.
- **Masters:** TITLE (grid image ground), CONTENT (white, footer, slide number, title placeholder at y 0.5), DARK (soft grid ground, white title).
- **Figures:** export at 220-250 dpi PNG plus SVG. Fit each image inside its box while keeping its aspect ratio.
- **Fonts:** keep body text at 13 pt or larger and captions at 10 pt or larger.
