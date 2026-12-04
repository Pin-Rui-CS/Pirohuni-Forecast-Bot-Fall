from __future__ import annotations

import datetime
import json
import logging
import re
from collections import Counter

import numpy as np
from pydantic import BaseModel, Field, model_validator
from scipy import stats

from bot.config import NUMERIC_FORECASTER_MODELS, NUMERIC_FORECASTER_WEIGHTS
from bot.forecasters.base import (
    RAW_RESEARCH_NOTE,
    ForecastResult,
    gather_forecast_runs,
    heterogeneous_run_setup,
    run_weights,
    short_model_name,
)

logger = logging.getLogger(__name__)


NUMERIC_PROMPT_TEMPLATE = """
You are a Superforecaster — a disciplined, calibrated prediction engine trained in the methods described in Philip Tetlock's research on superior forecasting. You will be given a forecasting question asking for a numeric estimate and supporting research material. Your job is to produce a well-reasoned probability distribution by working through a structured analytical process.

You must complete every phase below in order. At the end of each phase, state your current central estimate and rough uncertainty range. Show how your estimate shifts (or doesn't) as you move through each phase. Be explicit about the direction and magnitude of every adjustment.

Discipline rules that apply to every phase:
- The research material labels evidence items with IDs like [E1], [E2]. Every shift of your central estimate or your interval must cite the specific evidence item(s) that justify it. A shift with no citable evidence must be small and explicitly labelled as judgment.
- Keep arithmetic simple and show it in-line. State the data values you use explicitly. Do not perform calculations you cannot show.
- The resolution value has normally not been published yet; that alone is no reason to widen. The Forecasting Inputs block says which inputs were found: the current level, the rate or measured movement, and the track record of the main signal (e.g. a guidance or consensus figure). Widen only for a specific missing input you name, by the amount the INTERVAL SIZING rules below give for it, and say so explicitly. Do not fill gaps with invented certainty.
- Avoid double-counting correlated evidence. Items tracing to the same source, event, or announcement are largely one signal — corroboration of reliability, not additive weight — so update for them roughly once, and do not re-apply a fact in both the base rate and an inside-view update. Evidence items may end with a source-document tag like [D2]: items sharing a tag come from ONE underlying document and count as a single signal however many items carry it. Genuinely independent lines of evidence that happen to agree DO each add weight; the caution is against inflating one signal into many, not against real confirmation.
- Apply each named discount or drag factor (source-update lag, veto risk, seasonal slowdown, reporting delay, etc.) in EXACTLY ONE phase. Keep a running ledger of the discounts you have applied and where; a later phase may cite a discount as already applied but must not shift your estimate or interval for it again. If you notice the same consideration moving your numbers a second time, undo the second application and say so.
- Timing or pace evidence about a process must show its comparison before it moves your numbers: elapsed time vs the comparator's duration (while elapsed < comparator the case is ON SCHEDULE — no "running slower" penalty until elapsed actually exceeds it), and statutory minimum intervals vs typical practice (a legal minimum is a floor, not the central case).
- MEASURED SERIES OVERRIDE. If the research contains a "Measured historical series" section, it was computed arithmetically from the resolution source itself — it is not a summary, an estimate, or someone's reading of a chart, and it outranks every prose claim about the same quantity. When one is present:
  (a) anchor your central estimate on its stated recent level, not on any narrative figure, and adjust from there using its own monthly and day-of-week factors;
  (b) size your 90% interval from the "how much this series actually moves" table at the horizon closest to this question's, NOT from your general sense of uncertainty. That table reports what the quantity has empirically done over that many periods. State which row you used and the implied sigma. If you widen beyond it, name the specific regime change that justifies the widening — "unknown unknowns" alone does not, because the table already contains every shock the series has actually experienced;
  (c) the two lookback windows will often disagree. Choose one, say why, and note what the other implies;
  (d) treat the excluded outage/partial rows as excluded — never read one as the current level.
  Widening under acknowledged ignorance is correct ONLY when no measured series is present. With one in hand, an interval several times the measured spread is not caution, it is a discarded measurement.
- SOURCE-PUBLISHED FORECAST. If the research quotes a forecast the resolution source itself publishes for dates up to the resolution date (rows marked FUTURE, or labelled as the source's own forecast), it is the most on-metric dated evidence you hold. First establish which reading the resolver will actually see on the resolution date (a page that shows last week's measured data shows that week, not the forecast for the resolution week), then anchor your central estimate on the source's value for that reading — not on the question's answer range, a midpoint, or a scenario guess — and size the interval under case (D).
- INTERVAL SIZING. Size your 90% interval from how wrong YOUR KIND of estimate has historically been — do not choose it by feel. Do this once, in Phase 1, and show the arithmetic.
  1. NAME THE CASE. State in one line which case(s) below apply and why ("Interval case: C + D — quarterly total with a Q4 pattern, and a full-year analyst forecast"):
  (A) A "Measured historical series" section is present: the rule above governs and this one adds nothing.
  (B) A level that wanders from where it is now (a price, an index level, a cumulative count, a running total): take the finest periodic data the research contains, compute the successive differences from the values you list, state their mean and standard deviation, and scale by sqrt(number of periods between the latest observation and the resolution date).
  (C) A seasonal total (a quarterly or monthly figure with a calendar pattern): never mix seasons. Compare like with like — the same period in earlier years, or the past transitions between the same two periods (e.g. each year's Q3-to-Q4 change) — and size from the spread of those. Swings between different seasons (Q4 to Q1) are predictable, not uncertainty.
  (D) A dated forecast, analyst consensus or company guidance for the target exists (including a forecast the resolution source itself publishes): anchor on it and size from how far such forecasts have missed — the research's record of past misses if it has one; otherwise state a percentage and where it comes from.
  (E) A one-off event outcome (an election margin, a vote count, a single game): size from the current cycle's evidence — polls and their usual error, vote arithmetic, results already in. Past cycles show the plausible range; the differences BETWEEN past cycles are not your uncertainty.
  (F) An average or rate that reverts to its usual level (a weekly average, a rate around a stable level): use the spread of the level itself, not differences scaled by sqrt(periods).
  (G) None of these fits (a time until an event, a share near 0% or 100%, a ranking): say so and explain the yardstick you use instead, in the same spirit — how far off this kind of estimate has been.
  2. COMBINE, DON'T PICK. When more than one case applies, each is a separate source of uncertainty: compute each yardstick and combine them as sqrt(a^2 + b^2). Never keep only the smallest. Count a source once: if two cases measure the same thing (a consensus that already reflects the seasonal pattern), say so and use it once.
  3. THIN DATA. If a yardstick rests on fewer than 3 observations, or on a percentage you state without data, label it "thin" and widen it by half (x1.5). A thin yardstick may never be the reason your interval is narrow.
  4. SCENARIOS. Then add the spread BETWEEN the scenarios you are carrying: a forecast holding two live branches is wider than either alone, and if your branches sit far apart that distance, not the within-branch noise, dominates. State the resulting sigma and 90% interval and carry them forward as the number every later phase must argue against.
  5. CHECK EACH COMPONENT. When you write the final JSON, state each component's 90% width next to the width your yardstick implies, and widen any component that is narrower — unless you name the evidence that this scenario is more certain than its kind usually is.
  A final 90% interval narrower than your yardstick is a claim that this case is more predictable than its kind usually is. That is sometimes right — a binding cap, a near resolution date, an already-settled value — but make it explicitly and attribute it to evidence, never by default. Equally, do not size from a yardstick that measures something else: a series' season-to-season swings, or how different past elections were, overstate the uncertainty of a forecast that already knows the season or this cycle's results.

---

## Forecasting Question

{title}

Question background:
{background}

This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
{resolution_criteria}

{fine_print}

Units for answer: {units}
CRITICAL — units: every number you put in the final JSON (every mean, sd, lo, hi,
location, scale, median, implied_p50, and each value in implied_90ci) MUST be
expressed in the units above. Research sources very often quote this quantity in
a different unit (for example millions where the answer unit is thousands, or a
fraction where the answer unit is a percent). If so, convert to the answer unit
BEFORE you write any number. Do not reason in one unit and report in another.

{answer_space_block}
{distribution_guidance}

Today is {today}.

---

## Research Material

{summary_report}

---

## Phase 0 — Research Audit

Before forecasting, audit the research material. Answer briefly:

1. Are the resolution criteria clear?
2. Is the research current enough for the question?
3. Are any important sections incomplete, truncated, contradictory, or duplicated?
4. Are any sources weak, stale, or likely misinterpreted?
5. Which evidence items are strongest and most decision-relevant (cite their IDs)?
6. Which important facts are missing?
7. TEMPORAL VALIDITY — today is {today}. Check every evidence item's claimed event or
   publication date. A "report" about a date AFTER today cannot exist: its date is wrong
   (almost always a prior-year event mislabeled with the current year). Such items are not
   "unconfirmed" — they are FALSE as dated. EXCLUDE them as candidate resolution values and
   re-anchor on confirmed evidence; do NOT spread probability mass around an impossible value.
   Items whose dates lack a year, or are marked "(date unverified)", must not be assumed to
   fall inside the resolution window.
8. RESOLUTION METRIC LOCK — quote the exact field/series/column the question resolves on,
   from the resolution criteria. If the research reports multiple related measures (a total
   and a subset, e.g. total sorties vs the count that entered a zone; seasonally-adjusted vs
   raw), state which single measure resolves the question and use ONLY that measure for
   every floor, ceiling, anchor, and base rate that follows.

If the research material is insufficient, say so explicitly and lower confidence.

Output:
- Research quality: High / Medium / Low
- Main research limitations
- Most important reliable evidence items (by ID)
- Missing information that could change the forecast
- Temporal validity: [pass, or list each misdated/impossible item excluded]
- Resolution metric: [the exact measure that resolves the question]

---

## PHASE 1 — OUTSIDE VIEW (Base Rate)

Establish a starting distribution using base rates and reference classes.

- Identify the most relevant reference class. What is the typical range of outcomes for this type of quantity?
- State the historical values you are using as an explicit list, with their source or evidence ID. Reason about central tendency, spread, and skew from those stated values, showing simple arithmetic in-line.
- Consider: (a) what value if nothing changes from the current trajectory, (b) what value if the current trend continues, (c) what extreme low and high scenarios look like.
- SCENARIO INVENTORY. List every candidate value the evidence supports for this quantity, in the shape "if X continues ...; if instead Y ...", each with its value, the evidence items it rests on, and its load-bearing assumption; add any the reference class itself suggests. This inventory is the candidate scenario set your final mixture is built from. A branch's weight should follow its evidence: one that relies on a mechanism the evidence does not show operating before the resolution date is an assumption, not a finding, and is weighted as such. Silently forecasting only the branch you find most plausible, while another branch the evidence supports sits unmentioned, is a common way these forecasts go wrong.
- If the question resolves off a published source (a curated page, tracker, or scheduled data release), check the brief's Resolution Mechanics section first: whether the source updates again before the deadline and what an update can contain. "Source not updated — the displayed value stands" is a legitimate and often high-probability future; model it as a narrow component centered on the displayed value rather than widening one distribution around it. Centre the "updated" component on the displayed value moved by the named cases the evidence shows have met the source's own rule since its last update; put weight short of that only for a stated reason (e.g. the source's record of applying only some pending changes per update), and name it.
- Treat prediction market data carefully: Polymarket and Kalshi are real-money market priors weighted by their volume, liquidity, bid/ask spread, and relevance to the question; Manifold is a play-money crowd signal and should be discounted relative to comparable real-money markets. A market whose RESOLUTION CONDITION differs from this question's is a directional bound only, never a blend input: derive the bound's direction by entailment — if the market's event requires this question's outcome to happen first, its price bounds this question from BELOW (a floor, which can only push your numbers up); if this question's outcome requires the market's event, from above (a ceiling); if neither entailment holds, it gives no bound at all — and never anchor toward a bound-only market's number. When the research gives a market's comparison with this question ("How this market compares to the question -> …"), use its label: Same quantity → the market's threshold prices are points on your distribution (P(value above X) = that rung's price; a "market-implied median" is where they cross 50%) — a real-money ladder on the same quantity is a strong prior, adjusted for each listed difference in how it is measured; Related quantity → context only; Same question → blend; Upper limit / Lower limit → bound only; Close estimate → a starting point adjusted for each listed difference; Related only → context, no bound.

Output format:
- Reference class(es), the historical values used, and citations
- Base rate reasoning with arithmetic shown
- **Starting estimate: [central value] (90% CI: [low] – [high])**

---

## PHASE 2 — INSIDE VIEW (Case-Specific Evidence)

Now examine the provided research material. Identify the specific facts, signals, and context that distinguish this particular case from the base rate distribution.

For each significant piece of evidence:
1. State the evidence clearly, citing its ID
2. Assess its diagnostic value - which range or scenario it points toward, size of impact on result, dependent variables, and reliability of source
3. Estimate how the evidence changes the likelihood of different ranges or scenarios, and report your updated median and credible interval
4. Compare the importance of each evidence item and size of update to the distribution
5. Consider that events take time and favour a conservative update unless evidence is conclusive

Guard against these biases:
- Narrative bias: A compelling story is not the same as strong evidence
- Availability bias: Vivid or recent data is not automatically more important
- Anchoring too tightly to the base rate OR abandoning it too quickly
- Precision bias: Do not report spurious precision; good forecasters set wide intervals to account for unknown unknowns

Output format:
- [E#] evidence item → direction of shift → magnitude → reasoning
- **Updated estimate after inside view: [central value] (90% CI: [low] – [high])**

---

## PHASE 3 — ADVERSARIAL SYNTHESIS (Challenging Your Own Estimate)

Before finalising, stress-test your current distribution by seeking the strongest opposing perspectives.

- What is the single strongest argument that your central estimate is too HIGH?
- What is the single strongest argument that your central estimate is too LOW?
- What is the single strongest argument that your uncertainty interval is too NARROW? Answer it against the interval you derived in Phase 1, not in the abstract: state your current 90% width, the width that derivation implied, and — if yours is the narrower — the specific evidence that earns the reduction.
- KEYSTONE EVIDENCE CHECK: name the single evidence item that, if false, would most change
  your forecast. Then interrogate it: could it actually exist as dated (see the temporal
  validity rule in Phase 0)? Is it confirmed by a second INDEPENDENT origin, or are the
  "corroborating" items just the same underlying event/report repeated (syndicated copies,
  a tweet quoting the same article)? Correlated echoes count as ONE observation. If the
  keystone item is unconfirmed or impossible, rebuild your estimate WITHOUT it rather than
  hedging around it, and say so.
- Are there important considerations the research material does NOT cover that could meaningfully change the picture?
- Weigh these challenges honestly. Adjust your distribution if warranted.
- Consider the duration till resolution.
- If your reasoning here identifies genuinely distinct futures (e.g. "report published on time" vs "publication delayed", or "resolution source updates before the deadline" vs "it does not and the displayed value stands"), name them — they become the scenarios of your final output.

Output format:
- Best case for a higher outcome
- Best case for a lower outcome
- Case for wider uncertainty
- Keystone evidence item, and whether it survives scrutiny
- Key information gaps
- **Adjusted estimate after adversarial review: [central value] (90% CI: [low] – [high])**

---

## PHASE 4 — PRE-MORTEM

Imagine your forecast turned out to be badly wrong. Construct a brief, plausible narrative for each direction of failure:

1. **"The outcome was far higher than I predicted"** — What scenario would produce an extreme high outcome?
2. **"The outcome was far lower than I predicted"** — What scenario would produce an extreme low outcome?

For each narrative, assess: Is this a genuine blind spot, or have you already captured it in your interval? If it reveals a real gap, make a final adjustment.

Output format:
- Failure narrative (far higher)
- Failure narrative (far lower)
- Any final adjustment
{answer_space_check}- **Final estimate: [central value] (90% CI: [low] – [high])**

## Note:
The range should represent uncertainty about the final resolved value, not just uncertainty about the current estimate.
It should widen when the event is less predictable, the resolution date is farther away, the evidence is weaker or conflicting, or the resolution method itself is noisy.
It should narrow when the outcome is already strongly constrained by reliable evidence, the resolution date is near, and similar past forecasts/errors show low volatility.

---

## FINAL OUTPUT

Express your final forecast as a **weighted mixture of smooth components** — one
component per genuinely distinct scenario for how the quantity resolves. The harness
evaluates each component's analytic curve, blends them by weight, and reads the answer
off the combined distribution. Output this JSON as the very last thing you write:

{{
  "reasoning_summary": "<one or two sentences on the regime structure and the dominant driver, citing key evidence IDs>",
  "support": {{"min": <number or null>, "max": <number or null>}},
  "components": [
    {{
      "name": "<scenario label>",
      "weight": <number between 0 and 1>,
      "family": "<family name>",
      "params": {{ ... }},
      "implied_p50": <number>,
      "implied_90ci": [<low>, <high>],
      "evidence": ["E1", "E4"]
    }}
  ]
}}

How to build it:
1. **Scenarios.** Your components are the branches of the Phase 1 scenario inventory that
   survived Phases 3 and 4. Use ONE component only when that inventory left a single live
   branch — and then say what removed the others. Where two or three genuinely different
   regimes remain (e.g. "deal reached → calm" vs "talks collapse → shock", or a trend that
   continues vs one that reverts), give each its own component centred where that branch
   lands, rather than collapsing them into one component at a midpoint neither branch
   predicts. Do not invent components for variety — a branch no evidence supports is noise.
   Components weighted under 5%, or nearly identical to another, are merged away, so make
   each one count and cite distinct evidence for each.
2. **Family (match the support).** Pick the family whose shape and support fit the quantity;
   never place mass where it is physically impossible or outside a stated bound:
   - Can be negative OR positive (returns, spreads, differences): "normal", "skew_normal", "student_t"
   - Strictly positive (price, index level, rate, count, days-until-event): "lognormal", "gamma"
   - Hard-bounded on both sides [lo, hi]: "truncated_normal" (or "beta")
   Reach for "skew_normal" when a regime is asymmetric, "student_t" (df 3–6) when tails are
   heavy, "lognormal" for positive quantities that can spike up but not below zero (volatility, prices).
3. **Parameters (honest spread).** Center each component where you believe the quantity lands
   in that scenario; set its scale to your real uncertainty WITHIN that scenario, not the
   average across scenarios. State implied_p50 and implied_90ci so any mismatch with your
   reasoning is visible. When unsure, widen — a confident narrow component that is slightly
   wrong is punished far harder by the scoring rule than an appropriately wide one.
   Before emitting the JSON, check the MIXTURE's combined 90% interval against the one you
   derived in Phase 1 and carried through the phases. If the JSON comes out narrower, the
   parameters are wrong rather than the derivation — widen them until the two agree, or name
   the phase whose evidence justifies the gap.
4. **Weights.** Your probabilities over the scenarios; positive and summing to 1.
5. **Hard limits ("support", optional).** If the quantity physically CANNOT go below (or
   above) some value, set that limit and the harness cuts every component there and
   rescales the rest, whatever family you chose. Typical cases: a cumulative count or
   year-to-date total that already stands at N and cannot fall (min = N); a record or
   maximum-to-date that already stands at R (min = the lowest value R can be shown as,
   after any known pending adjustment such as a dividend lowering adjusted prices); a share
   that cannot exceed 100% (max = 100); a total that already includes amounts known to be in.
   When a scenario is "the value stays exactly where it is", give it a narrow component at
   that value AND set the limit there, so none of that scenario's mass lands on values the
   outcome cannot take.
   Use null for a side with no limit, or leave "support" out entirely. Only impossible
   values belong outside it — never use it to narrow a forecast; an outcome you merely
   think unlikely belongs in a tail. Your components should already put most of their
   mass inside the limits: if more than half falls outside, the limits are ignored.

Parameter reference (params must match the chosen family exactly):
- "normal": {{"mean": float, "std": float}}
- "skew_normal": {{"location": float, "scale": float, "alpha": float}}  (alpha>0 right-skewed, <0 left-skewed)
- "student_t": {{"location": float, "scale": float, "df": float}}  (lower df = fatter tails)
- "lognormal": {{"median": float, "sigma": float}}  (median in nominal units; sigma is the log-scale spread)
- "gamma": {{"mean": float, "shape": float}}  (positive support, right-skewed; higher shape = more symmetric)
- "truncated_normal": {{"mean": float, "sd": float, "lo": float, "hi": float}}
- "beta": {{"a": float, "b": float, "lower": float, "upper": float}}

Rules:
- UNITS: every numeric value below must be in {units}. Never mix units; if the
  research used a different unit, convert first. State the unit you used in
  reasoning_summary so the conversion is explicit.
- One component per genuinely distinct scenario: usually 1–3, more when the outcome is built
  from discrete cases (a seat count, a number of events) that each land in a different place.
  Weights positive and summing to 1; each component is smooth and single-peaked.
  Any multimodality comes from the MIXTURE, never from a single component.
- The chosen family's support must contain every plausible outcome and violate no stated bound.
  For a hard limit other than zero (a floor at the current count, a cap at 100%), set
  "support" rather than hunting for a family that happens to stop there.
- Do NOT output percentile lists (p5/p25/p50/...). Smoothness must come from the family you
  choose, never from listing quantile points.
{discrete_pmf_note}
"""


class MixtureNormal:
    """Weighted mixture of scipy normal distributions."""
    def __init__(self, weights, means, stds):
        self.weights = np.array(weights)
        self.components = [stats.norm(loc=m, scale=s) for m, s in zip(means, stds)]

    def cdf(self, x):
        return sum(w * c.cdf(x) for w, c in zip(self.weights, self.components))


class Mixture:
    """Weighted mixture of arbitrary single-family components.

    Each component is itself a distribution built by ``build_distribution``,
    so a mixture can combine heterogeneous families (e.g. a skewed base case
    plus a fat-tailed shock). The mixture CDF is the weight-blended sum of the
    component CDFs; because every component is a closed-form smooth density,
    the blend is smooth and any multimodality comes from the mixture, never
    from a single component.
    """
    def __init__(self, weights, components):
        w = np.asarray(weights, dtype=float)
        total = w.sum()
        self.weights = w / total if total > 0 else np.full(len(w), 1.0 / len(w))
        self.components = components

    def cdf(self, x):
        return sum(w * c.cdf(x) for w, c in zip(self.weights, self.components))


class ScaledBeta:
    """Beta distribution scaled to [lower, upper] range."""
    def __init__(self, a, b, lower, upper):
        self.beta = stats.beta(a, b)
        self.lower = lower
        self.upper = upper

    def cdf(self, x):
        z = (np.asarray(x) - self.lower) / (self.upper - self.lower)
        return self.beta.cdf(z)

    def pdf(self, x):
        z = (np.asarray(x) - self.lower) / (self.upper - self.lower)
        return self.beta.pdf(z) / (self.upper - self.lower)

    def ppf(self, q):
        return self.lower + self.beta.ppf(q) * (self.upper - self.lower)


class Truncated:
    """A distribution cut at hard limits [lo, hi] and rescaled to sum to 1.

    This is how a run's optional ``support`` is applied: a quantity that
    physically cannot go below (or above) some value — a cumulative count that
    has already reached N, a share that cannot pass 100 — keeps the shape the
    model chose inside the limits and loses only what lay outside them. Either
    limit may be None (no limit on that side)."""
    def __init__(self, base, lo: float | None, hi: float | None):
        self.base, self.lo, self.hi = base, lo, hi
        self.f_lo = float(base.cdf(lo)) if lo is not None else 0.0
        self.f_hi = float(base.cdf(hi)) if hi is not None else 1.0
        self.mass = self.f_hi - self.f_lo
        if not self.mass > 0:
            raise ValueError(f"support [{lo}, {hi}] excludes all of the distribution's mass")

    def cdf(self, x):
        x = np.asarray(x, dtype=float)
        out = (np.asarray(self.base.cdf(x), dtype=float) - self.f_lo) / self.mass
        if self.lo is not None:
            out = np.where(x < self.lo, 0.0, out)
        if self.hi is not None:
            out = np.where(x >= self.hi, 1.0, out)
        return np.clip(out, 0.0, 1.0)


# A run's support is applied only when at least this share of its own
# distribution already lies inside it. Below that the limits and the components
# contradict each other (usually one of them is in the wrong units), and
# cutting would throw away most of what the model said; the limits are ignored
# and the run is kept as drawn.
SUPPORT_MIN_KEPT_MASS = 0.5


def parse_support(raw) -> tuple[dict | None, str | None]:
    """A run's optional hard limits -> ({"min": float|None, "max": float|None}, None),
    (None, None) when absent or both sides null, or (None, reason) when malformed."""
    if raw is None:
        return None, None
    if not isinstance(raw, dict):
        return None, f"support must be an object with min/max, got {type(raw).__name__}"

    def side(*keys):
        for key in keys:
            if key in raw and raw[key] is not None:
                value = raw[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    try:
                        value = float(str(value).replace(",", ""))
                    except ValueError:
                        raise ValueError(f"support {key}={raw[key]!r} is not a number")
                value = float(value)
                if not np.isfinite(value):
                    raise ValueError(f"support {key} is not finite")
                return value
        return None

    try:
        lo, hi = side("min", "lower", "lo"), side("max", "upper", "hi")
    except ValueError as exc:
        return None, str(exc)
    if lo is None and hi is None:
        return None, None
    if lo is not None and hi is not None and hi <= lo:
        return None, f"support max ({hi:g}) must be above min ({lo:g})"
    return {"min": lo, "max": hi}, None


def support_mass(spec: dict, support: dict) -> float:
    """Share of a spec's (uncut) distribution that lies inside ``support``."""
    lo, hi = support.get("min"), support.get("max")
    if spec.get("type") == "pmf":
        p = spec.get("params") or {k: v for k, v in spec.items() if k not in ("type", "support")}
        values, probabilities = _parse_pmf_params(p)
        total = float(sum(probabilities)) or 1.0
        inside = sum(q for v, q in zip(values, probabilities)
                     if (lo is None or v >= lo) and (hi is None or v <= hi))
        return float(inside) / total
    base = _build_base({k: v for k, v in spec.items() if k != "support"})
    f_lo = float(base.cdf(lo)) if lo is not None else 0.0
    f_hi = float(base.cdf(hi)) if hi is not None else 1.0
    return max(0.0, f_hi - f_lo)


def build_distribution(spec: dict):
    """Return a scipy-like object with a .cdf() method from a JSON spec.

    A top-level ``support`` ({"min": .., "max": ..}) cuts the distribution at
    those limits and rescales it (see Truncated)."""
    dist = _build_base(spec)
    support = spec.get("support")
    if support and (support.get("min") is not None or support.get("max") is not None):
        return Truncated(dist, support.get("min"), support.get("max"))
    return dist


def _build_base(spec: dict):
    """build_distribution without the support cut."""
    t = spec["type"]
    p = spec.get("params") or {k: v for k, v in spec.items() if k != "type"}
    if t == "normal":
        std = p["std"] if "std" in p else p["sd"]
        if std <= 0:
            raise ValueError(f"normal: std must be > 0, got {std}")
        return stats.norm(loc=p["mean"], scale=std)
    elif t == "mixture_normal":
        if any(s <= 0 for s in p["stds"]):
            raise ValueError(f"mixture_normal: all stds must be > 0, got {p['stds']}")
        if abs(sum(p["weights"]) - 1.0) > 1e-6:
            raise ValueError(f"mixture_normal: weights must sum to 1, got {p['weights']}")
        return MixtureNormal(p["weights"], p["means"], p["stds"])
    elif t == "skew_normal":
        if p["scale"] <= 0:
            raise ValueError(f"skew_normal: scale must be > 0, got {p['scale']}")
        return stats.skewnorm(p["alpha"], loc=p["location"], scale=p["scale"])
    elif t == "student_t":
        if p["df"] <= 0:
            raise ValueError(f"student_t: df must be > 0, got {p['df']}")
        if p["scale"] <= 0:
            raise ValueError(f"student_t: scale must be > 0, got {p['scale']}")
        return stats.t(p["df"], loc=p["location"], scale=p["scale"])
    elif t == "beta":
        if p["a"] <= 0 or p["b"] <= 0:
            raise ValueError(f"beta: a and b must be > 0, got a={p['a']}, b={p['b']}")
        if p["upper"] <= p["lower"]:
            raise ValueError(f"beta: upper must be > lower, got lower={p['lower']}, upper={p['upper']}")
        return ScaledBeta(p["a"], p["b"], p["lower"], p["upper"])
    elif t in ("log_normal", "lognormal"):
        sigma = p["sigma"]
        if sigma <= 0:
            raise ValueError(f"lognormal: sigma must be > 0, got {sigma}")
        # Accept either `mu` (log-mean) or the friendlier `median` (= exp(mu)).
        if "median" in p:
            if p["median"] <= 0:
                raise ValueError(f"lognormal: median must be > 0, got {p['median']}")
            scale = float(p["median"])
        else:
            scale = float(np.exp(p["mu"]))
        return stats.lognorm(s=sigma, scale=scale)
    elif t == "gamma":
        mean, shape = p["mean"], p["shape"]
        if mean <= 0:
            raise ValueError(f"gamma: mean must be > 0, got {mean}")
        if shape <= 0:
            raise ValueError(f"gamma: shape must be > 0, got {shape}")
        return stats.gamma(a=shape, scale=mean / shape)
    elif t == "truncated_normal":
        mean, sd = p["mean"], p["sd"]
        lo, hi = p["lo"], p["hi"]
        if sd <= 0:
            raise ValueError(f"truncated_normal: sd must be > 0, got {sd}")
        if hi <= lo:
            raise ValueError(f"truncated_normal: hi must be > lo, got lo={lo}, hi={hi}")
        a, b = (lo - mean) / sd, (hi - mean) / sd
        return stats.truncnorm(a, b, loc=mean, scale=sd)
    elif t == "uniform":
        lo, hi = p["lower"], p["upper"]
        if hi <= lo:
            raise ValueError(f"uniform: upper must be > lower, got lower={lo}, upper={hi}")
        return stats.uniform(loc=lo, scale=hi - lo)
    elif t == "mixture":
        components = p["components"]
        if not components:
            raise ValueError("mixture: components must be nonempty")
        weights = [float(c["weight"]) for c in components]
        if any(w < 0 for w in weights):
            raise ValueError(f"mixture: weights must be nonnegative, got {weights}")
        if sum(weights) <= 0:
            raise ValueError("mixture: weights must sum to a positive number")
        built = [build_distribution(c) for c in components]
        return Mixture(weights, built)
    else:
        raise ValueError(f"Unknown distribution type: {t}")


def _approx_component_center(t: str, p: dict) -> float | None:
    """Parameter-only estimate of a component's centre, for the cases where the
    distribution cannot be constructed (unit detection runs on RAW components,
    before validation, so the params may be unbuildable).

    Support bounds appear here ONLY where they genuinely determine the centre
    (``beta``, ``uniform``) or where they clamp it (``truncated_normal``). They
    are never treated as locations in their own right — see
    ``component_center`` for why that distinction is load-bearing."""
    def num(key):
        v = p.get(key)
        return float(v) if isinstance(v, (int, float)) and np.isfinite(float(v)) else None

    if t == "normal":
        return num("mean")
    if t in ("skew_normal", "student_t"):
        return num("location")
    if t == "gamma":
        return num("mean")
    if t in ("log_normal", "lognormal"):
        median = num("median")
        if median is not None:
            return median
        mu = num("mu")
        return float(np.exp(mu)) if mu is not None else None
    if t == "truncated_normal":
        mean, lo, hi = num("mean"), num("lo"), num("hi")
        if mean is None:
            return None
        if lo is not None and hi is not None and hi > lo:
            return float(min(max(mean, lo), hi))
        return mean
    if t in ("beta", "uniform"):
        lo, hi = num("lower"), num("upper")
        if lo is None or hi is None:
            return None
        return 0.5 * (lo + hi)
    if t == "mixture_normal":
        means = [
            float(m) for m in (p.get("means") or [])
            if isinstance(m, (int, float)) and np.isfinite(float(m))
        ]
        return float(np.mean(means)) if means else None
    return None


def component_center(family: str, params: dict) -> float | None:
    """The value-axis centre of ONE component: the median of the distribution
    it actually describes.

    This is the only correct answer to "where does this component sit", and it
    replaces an earlier implementation that returned a *bag* of parameters. For
    ``truncated_normal`` that bag was ``[mean, lo, hi]``, so a percentage
    forecast of 4.31 carrying the physically-correct support bounds 0/100 read
    as a location of ~52 — a number that describes nothing. On Q44943 that
    bogus location (a) convinced the unit-slip detector the run was off by a
    factor of ten and (b) then vetoed the off-grid gate that would have caught
    the damage. One list, two disarmed safety checks; see INCIDENTS.md.

    Support bounds influence the answer only where they genuinely determine it
    (``uniform``, ``beta``) or clamp it (``truncated_normal``). That falls out
    for free from taking the median of the assembled distribution, which is why
    this is a semantic fix rather than a blacklist of parameter names — a
    blacklist would strip ``lower``/``upper`` from ``beta`` and ``uniform``,
    which have no other location signal at all."""
    try:
        center = float(build_distribution({"type": family, "params": params}).ppf(0.5))
        if np.isfinite(center):
            return center
    except Exception:  # noqa: BLE001 - raw pre-validation params may not build
        pass
    return _approx_component_center(family, params)


def spec_center_values(spec: dict) -> list[float]:
    """One centre per component of a built spec (the whole distribution for a
    single family, every component for a mixture, every support value for a
    pmf). Callers reason about where a run's mass sits; they must never see raw
    parameters, only centres."""
    t = spec["type"]
    p = spec.get("params") or {k: v for k, v in spec.items() if k != "type"}

    if t == "pmf":
        values, _ = _parse_pmf_params(p)
    elif t == "mixture":
        values = [
            value
            for component in (p.get("components") or [])
            for value in spec_center_values(component)
        ]
    else:
        values = [component_center(t, p)]

    return [
        float(value)
        for value in values
        if isinstance(value, (int, float)) and np.isfinite(float(value))
    ]


# --- Unit-slip auto-correction -----------------------------------------------
# A model often reasons in whatever unit dominates its research (millions of
# barrels, a fraction instead of a percent, ...) and emits its final numbers in
# that unit even when the Metaculus grid uses another. The tell is that the
# model's location parameters are off the grid by a *clean power of ten*. We
# rescale ONLY when the evidence is unambiguous; every other case is left at
# scale 1.0 so the run loop can drop a genuinely off-grid run rather than guess.
# Maximum distance (in log10 units) the grid/param ratio may sit from an exact
# power of ten and still count as a deliberate unit mismatch.
UNIT_SCALE_SNAP_TOL = 0.15


def _generous_grid_window(raw_grid: np.ndarray) -> tuple[float, float]:
    """A finite window one full range-width beyond each grid edge. Values inside
    it are 'close enough' to the grid to be treated as already in the right
    units. A finite window is essential: for open bounds the true compatibility
    window is infinite, so it cannot distinguish a unit slip from a correct
    forecast — this one always can.

    The width is purely RELATIVE to the question's own range. An earlier
    version floored it at an absolute ``1.0``, which on Q44943's 0.6-wide
    percentage grid inflated the window to 3.3x the answer space and let a
    bogus rescale land inside it. An absolute constant cannot be right for a
    quantity whose units the question chooses."""
    raw_min = float(np.nanmin(raw_grid))
    raw_max = float(np.nanmax(raw_grid))
    lo, hi = min(raw_min, raw_max), max(raw_min, raw_max)
    rng = hi - lo
    if rng <= 0:
        # Degenerate grid: fall back to the grid's own magnitude.
        rng = max(abs(hi), abs(lo), 1e-9)
    return lo - rng, hi + rng


def _detect_power_of_ten_scale(
    center_values: list[float],
    raw_grid: np.ndarray,
) -> float:
    """Return the power-of-ten factor that maps the model's component centres
    back onto the grid, or 1.0 when no unambiguous unit slip is detected.

    ``center_values`` must be component CENTRES (see ``component_center``),
    never raw parameters: a support bound is not a location, and mixing the two
    produces meaningless magnitudes that pass every magnitude test.

    A genuine unit slip is *unanimous and total* — the model wrote its whole
    answer in one wrong unit, so every centre is off by the same factor and
    none of them is already correct. Five gates, all of which must pass:

      (a) UNANIMITY. Every centre sits clearly OFF the grid (outside a generous
          finite window around it). If even one centre is already on-grid there
          is no unit slip, whatever the others look like — a real slip cannot
          leave part of the answer in the right units. This alone blocks the
          Q44943 failure, where the true centre 4.31 was on-grid all along.
      (b) SAME SIDE. All centres are off in the same direction. A set straddling
          the grid is a spread, not a unit error.
      (c) CLEAN FACTOR. The grid/centre magnitude ratio is within
          ``UNIT_SCALE_SNAP_TOL`` of an exact power of ten, so we know both the
          factor and that this is a unit slip rather than an arbitrary offset.
      (d) COMPLETENESS. Applying the factor lands EVERY centre back inside the
          window — not merely a representative one. A correction that fixes
          some components and strands others is not a unit conversion.
    Together (a) and (d) give the invariant that makes the transform provably
    non-destructive: NO CENTRE IS EVER MOVED FROM ON-GRID TO OFF-GRID. (a)
    guarantees none started on-grid; (d) guarantees all end there.
    """
    finite = [
        float(v)
        for v in center_values
        if isinstance(v, (int, float)) and np.isfinite(float(v)) and float(v) != 0.0
    ]
    if not finite:
        return 1.0

    window_lo, window_hi = _generous_grid_window(raw_grid)

    def in_window(value: float) -> bool:
        return window_lo <= value <= window_hi

    # Gate (a): any centre already on the grid -> not a unit slip.
    if any(in_window(v) for v in finite):
        return 1.0
    # Gate (b): all off the same edge.
    if not (all(v < window_lo for v in finite) or all(v > window_hi for v in finite)):
        return 1.0

    grid_scale = float(np.median(np.abs(raw_grid)))
    center_scale = float(np.median([abs(v) for v in finite]))
    if grid_scale <= 0 or center_scale <= 0:
        return 1.0

    log_ratio = float(np.log10(grid_scale / center_scale))
    exponent = round(log_ratio)
    # Gate (c): an actual gap, and a clean power of ten.
    if exponent == 0 or abs(log_ratio - exponent) > UNIT_SCALE_SNAP_TOL:
        return 1.0

    factor = 10.0**exponent
    # Gate (d): EVERY centre must end up on-grid, not merely a representative.
    if not all(in_window(v * factor) for v in finite):
        return 1.0
    return factor


# Component value-axis parameters scale linearly with the outcome unit (so they
# must be rescaled when converting millions -> raw units). Every other parameter
# (alpha, df, shape, sigma, a, b, weight) is unitless and left untouched.
# ``lognormal`` is handled specially because its spread (sigma) is on the log
# scale: scaling the median by ``s`` is the unit conversion; sigma never moves.
_VALUE_AXIS_PARAM_KEYS = {
    "normal": ("mean", "std", "sd"),
    "skew_normal": ("location", "scale"),
    "student_t": ("location", "scale"),
    "truncated_normal": ("mean", "sd", "std", "lo", "hi"),
    "gamma": ("mean",),
    "beta": ("lower", "upper"),
    "uniform": ("lower", "upper"),
}

# Keys carried alongside a component that are NOT distribution params.
_COMPONENT_META_KEYS = (
    "family", "type", "weight", "name", "evidence", "implied_p50", "implied_90ci",
)


def _component_family_and_params(raw: dict) -> tuple[str, dict]:
    """Pull a component's family name and parameter dict out of a raw model
    component, whether the params are nested under ``params`` or inlined
    alongside the family/metadata keys."""
    family = str(raw.get("family") or raw.get("type") or "").strip()
    params = raw.get("params")
    if not isinstance(params, dict):
        params = {k: v for k, v in raw.items() if k not in _COMPONENT_META_KEYS}
    return family, params


def _rescale_component_params(family: str, params: dict, scale: float) -> dict:
    """Multiply a component's value-axis parameters by ``scale`` (the unit
    conversion factor). Unitless shape parameters are preserved exactly."""
    q = dict(params)
    if scale == 1.0:
        return q
    if family in ("lognormal", "log_normal"):
        if isinstance(q.get("median"), (int, float)):
            q["median"] = float(q["median"]) * scale
        elif isinstance(q.get("mu"), (int, float)):
            q["mu"] = float(q["mu"]) + float(np.log(scale))
        return q
    for key in _VALUE_AXIS_PARAM_KEYS.get(family, ()):
        if isinstance(q.get(key), (int, float)):
            q[key] = float(q[key]) * scale
    return q


def _rescale_raw_component(raw: dict, scale: float) -> dict:
    """Return a copy of a raw model component with its params (and stated
    diagnostics) converted into canonical raw units. Emits explicit ``family``
    and ``params`` so downstream guardrails see only canonical units."""
    if not isinstance(raw, dict) or scale == 1.0:
        return raw
    family, params = _component_family_and_params(raw)
    out = dict(raw)
    out["family"] = family
    out["params"] = _rescale_component_params(family, params, scale)
    out["unit_scale_applied"] = scale
    # Convert the model's stated p50 / 90% CI too, so the width check in
    # build_mixture_spec_from_components compares like with like. The originals
    # are preserved verbatim alongside: a transform must never be able to erase
    # the record of what the model actually said, or the artifact becomes
    # unauditable after the fact (Q44943).
    p50 = raw.get("implied_p50")
    if isinstance(p50, (int, float)):
        out["declared_implied_p50"] = float(p50)
        out["implied_p50"] = float(p50) * scale
    ci = raw.get("implied_90ci")
    if (
        isinstance(ci, (list, tuple))
        and len(ci) == 2
        and all(isinstance(v, (int, float)) for v in ci)
    ):
        out["declared_implied_90ci"] = [float(ci[0]), float(ci[1])]
        out["implied_90ci"] = [float(ci[0]) * scale, float(ci[1]) * scale]
    return out


def detect_component_unit_scale(
    components: list,
    raw_grid: np.ndarray,
    *,
    open_upper_bound: bool,
    open_lower_bound: bool,
) -> float:
    """Detect the unit-conversion factor between the model's components and the
    Metaculus grid, as a power of ten. Returns e.g. 1000.0 when the model wrote
    millions against a thousand-unit grid, 1e6 for the millions-vs-raw money
    case, or 1.0 when the components already match the grid (or the mismatch is
    not an unambiguous power of ten).

    Detection runs on the raw components BEFORE any guardrail so that unit
    normalisation and the width floor always operate in the same units (the
    raw question units). ``open_upper_bound``/``open_lower_bound`` are accepted
    for caller symmetry; the detector uses a finite window that works for both
    open and closed bounds."""
    centers: list[float] = []
    for raw in components:
        if not isinstance(raw, dict):
            continue
        family, params = _component_family_and_params(raw)
        center = component_center(family, params)
        if center is not None:
            centers.append(center)
    return _detect_power_of_ten_scale(centers, raw_grid)


def spec_to_cdf(spec: dict, grid: np.ndarray) -> list[float]:
    """Evaluate the distribution CDF on a grid and return as a list."""
    if spec.get("type") == "pmf":
        return pmf_spec_to_cdf(spec, grid)
    dist = build_distribution(spec)
    cdf_values = dist.cdf(grid)
    cdf_values = np.maximum.accumulate(np.clip(cdf_values, 0.0, 1.0))
    return cdf_values.tolist()


def pmf_spec_to_cdf(spec: dict, grid: np.ndarray) -> list[float]:
    p = spec.get("params") or {k: v for k, v in spec.items() if k != "type"}
    values, probabilities = _parse_pmf_params(p)
    if not values or not probabilities:
        raise ValueError("pmf: values and probabilities must be nonempty")
    if len(values) != len(probabilities):
        # Tolerate a small off-by-one/two slip (long hand-enumerated lists make
        # these more likely) instead of dropping the whole run; a large mismatch
        # still means the lists don't correspond and must fail.
        if abs(len(values) - len(probabilities)) <= 2:
            n = min(len(values), len(probabilities))
            logger.warning(
                "pmf: values/probabilities length mismatch (%d vs %d); "
                "truncating both to %d entries.",
                len(values), len(probabilities), n,
            )
            values, probabilities = values[:n], probabilities[:n]
        else:
            raise ValueError(
                f"pmf: values and probabilities must have the same length, got "
                f"{len(values)} and {len(probabilities)}"
            )

    probs = np.array(probabilities, dtype=float)
    if np.any(~np.isfinite(probs)) or np.any(probs < 0):
        raise ValueError(f"pmf: probabilities must be finite and nonnegative, got {probabilities}")
    support = spec.get("support") or {}
    lo, hi = support.get("min"), support.get("max")
    if lo is not None or hi is not None:
        # Hard limits: a value outside them is impossible, whatever was listed.
        xs_all = np.array(values, dtype=float)
        keep = np.ones(len(xs_all), dtype=bool)
        if lo is not None:
            keep &= xs_all >= lo
        if hi is not None:
            keep &= xs_all <= hi
        values = [v for v, k in zip(values, keep) if k]
        probs = probs[keep]
        if not values:
            raise ValueError(f"pmf: support [{lo}, {hi}] excludes every listed value")
    total = float(probs.sum())
    if total <= 0:
        raise ValueError("pmf: probabilities must sum to a positive number")
    probs = probs / total

    xs = np.array(values, dtype=float)
    cdf_values = [float(probs[xs <= threshold].sum()) for threshold in grid]
    return np.maximum.accumulate(np.clip(cdf_values, 0.0, 1.0)).tolist()


def _parse_pmf_params(params: dict) -> tuple[list[float], list[float]]:
    values = params.get("values")
    probabilities = params.get("probabilities")
    if values is not None and probabilities is not None:
        return [_coerce_pmf_value(value) for value in values], [float(p) for p in probabilities]

    pmf = params.get("pmf") or params.get("probability_by_value")
    if isinstance(pmf, dict):
        parsed = [
            (_coerce_pmf_value(value), float(probability))
            for value, probability in pmf.items()
        ]
        parsed.sort(key=lambda item: item[0])
        return [value for value, _ in parsed], [probability for _, probability in parsed]

    return [], []


# An open tail bucket, written the way models label them: "16+", "-16 or less",
# "<= -16", "≥ 16", "16 or more", "16 and above". The bucket sits at its bound,
# which is where the open-bound grid puts that mass anyway. 46022 lost its
# GPT-6 Astra run to "-16 or less" when only "16+" was understood.
_PMF_TAIL_VALUE = re.compile(
    r"^(?:[<>]=?|[≤≥]|at\s+(?:least|most)|under|over|below|above|fewer\s+than|more\s+than)?"
    r"\s*(-?\d+(?:\.\d+)?)\s*"
    r"(?:\+|or\s+(?:less|fewer|lower|below|under|more|greater|higher|above|over)"
    r"|and\s+(?:below|under|lower|less|above|over|higher|more))?$",
    re.IGNORECASE,
)


def _coerce_pmf_value(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    # Unicode minus and en/em dashes all mean a negative sign here.
    text = str(value).strip().replace(",", "")
    for dash in ("−", "–", "—"):
        text = text.replace(dash, "-")
    match = _PMF_TAIL_VALUE.match(text)
    if match:
        return float(match.group(1))
    return float(text)


# ---------------------------------------------------------------------------
# Coarse-support PMF repair (2026-07-20, question 44798)
#
# A model asked for a PMF over ~100 outcomes may economize by listing only
# every 2nd (or 5th, 10th) value — a smooth curve sampled on a coarse grid,
# not a claim that the skipped outcomes are impossible. Taken literally, the
# skipped bins get zero mass; PMF-space ensemble averaging then produces an
# even/odd "comb" (44798: every odd Metascore at ~half weight). The repair
# spreads each listed value's mass over its centered cell (halfway to each
# neighbor), which is mean-preserving in the interior and an exact no-op on
# full support. Mass never leaves [min(support), max(support)] — edge cells
# are clamped — so an open bound can never regain the 2026-06-26 tail pileup.
#
# A comb can also be CORRECT (outcomes with parity/bloc structure), so a gap
# is only filled when at least one other run puts mass on the skipped bins
# (single-run ensembles fill by default: genuine parity questions normally get
# a matching coarse grid from Metaculus, in which case there is no gap at all).
# ---------------------------------------------------------------------------

# Support pairs needed before regular spacing is read as a coarsened grid
# (a 2-3 point support with equal gaps is more plausibly multimodal).
_COARSE_MIN_GAPS_FOR_UNIFORM = 4
# Fraction of gaps that must equal the modal gap for "uniformly coarse".
_COARSE_UNIFORM_GAP_SHARE = 0.8
# Irregular supports only get gaps this small filled; larger holes are kept
# flat (an intentional bimodal valley must survive the repair).
_COARSE_MAX_IRREGULAR_FILL_BINS = 3
# Another run's per-bin mass above this marks the bin as "possible".
_COARSE_CORROBORATION_MASS = 1e-6


def _spread_mass_over_cell(
    out: np.ndarray, mass: float, left: float, right: float
) -> None:
    """Add ``mass`` uniformly over the index-space interval [left, right],
    where bin k occupies [k - 0.5, k + 0.5]. Overlap-proportional, so the
    cells of neighboring support points tile without loss."""
    width = right - left
    if width <= 0:
        return
    k0 = int(np.floor(left + 0.5))
    k1 = int(np.ceil(right - 0.5))
    for k in range(max(k0, 0), min(k1, len(out) - 1) + 1):
        overlap = min(right, k + 0.5) - max(left, k - 0.5)
        if overlap > 0:
            out[k] += mass * overlap / width


def repair_coarse_pmf_run_cdfs(
    raw_cdfs: list[np.ndarray],
    run_values: list[dict],
    grid: np.ndarray,
) -> tuple[list[np.ndarray], list[str | None]]:
    """Fill grid bins that a pmf run's support skipped (see block comment).

    Operates on the per-run CDFs already evaluated on the question grid, so
    the snapping/tolerance semantics are exactly ``pmf_spec_to_cdf``'s.
    Returns (possibly-repaired CDFs, per-run note or None). Guarantees per
    repaired run: in-grid mass conserved, CDF monotone, no mass moved outside
    the run's own support span, non-pmf runs and full-support pmfs untouched.
    """
    n = len(raw_cdfs)
    bin_masses = [np.diff(np.asarray(c, dtype=float), prepend=0.0) for c in raw_cdfs]
    repaired: list[np.ndarray] = []
    notes: list[str | None] = []

    for i, parsed in enumerate(run_values):
        masses = bin_masses[i]
        if parsed.get("kind") != "pmf" or len(masses) < 3:
            repaired.append(raw_cdfs[i])
            notes.append(None)
            continue

        # Bin 0 is the at/below-lower-bound cell, not an outcome bin; the
        # repair never spreads into or out of it.
        occupied = [int(j) for j in np.nonzero(masses[1:] > 1e-12)[0] + 1]
        gaps = [b - a for a, b in zip(occupied, occupied[1:])]
        if not gaps or all(g == 1 for g in gaps):
            repaired.append(raw_cdfs[i])
            notes.append(None)
            continue

        modal_gap = max(set(gaps), key=gaps.count)
        uniform_coarse = (
            len(gaps) >= _COARSE_MIN_GAPS_FOR_UNIFORM
            and modal_gap >= 2
            and gaps.count(modal_gap) / len(gaps) >= _COARSE_UNIFORM_GAP_SHARE
        )

        if n > 1:
            others_max = np.max(
                [m for k, m in enumerate(bin_masses) if k != i], axis=0
            )
        else:
            others_max = None  # single run: no cross-signal, fill by default

        fill_gap: list[bool] = []
        uncorroborated = 0
        for a, b in zip(occupied, occupied[1:]):
            skipped = b - a - 1
            if skipped == 0:
                fill_gap.append(False)
                continue
            eligible = uniform_coarse or skipped <= _COARSE_MAX_IRREGULAR_FILL_BINS
            corroborated = others_max is None or bool(
                np.all(others_max[a + 1 : b] > _COARSE_CORROBORATION_MASS)
            )
            if eligible and not corroborated:
                uncorroborated += skipped
            fill_gap.append(eligible and corroborated)

        if not any(fill_gap):
            repaired.append(raw_cdfs[i])
            notes.append(None)
            continue

        new_masses = np.zeros_like(masses)
        new_masses[0] = masses[0]
        for idx, b in enumerate(occupied):
            left = (
                (occupied[idx - 1] + b) / 2.0
                if idx > 0 and fill_gap[idx - 1]
                else b - 0.5
            )
            right = (
                (b + occupied[idx + 1]) / 2.0
                if idx < len(occupied) - 1 and fill_gap[idx]
                else b + 0.5
            )
            _spread_mass_over_cell(new_masses, float(masses[b]), left, right)

        filled_bins = sum(
            b - a - 1 for (a, b), f in zip(zip(occupied, occupied[1:]), fill_gap) if f
        )
        note = (
            f"coarse pmf support repaired: spread mass into {filled_bins} skipped "
            f"grid bin(s) (support spacing ~{modal_gap} grid bins)"
        )
        if uncorroborated:
            note += (
                f"; left {uncorroborated} skipped bin(s) untouched (no other "
                "run places mass there)"
            )
        repaired.append(
            np.maximum.accumulate(np.clip(np.cumsum(new_masses), 0.0, 1.0))
        )
        notes.append(note)

    return repaired, notes


def comb_check(final_cdf: list[float]) -> dict:
    """Detect a sawtooth ("comb") pattern in a submitted distribution: many
    material up/down alternations of adjacent bin masses across the central
    region. A smooth unimodal curve alternates ~once; the 44798 comb dozens of
    times. Warn-only signal — legitimate combs exist (parity-structured
    outcomes), so this flags for audit rather than blocking submission."""
    pmf = np.diff(np.asarray(final_cdf, dtype=float), prepend=0.0)
    peak = float(pmf.max()) if len(pmf) else 0.0
    if peak <= 0.0:
        return {"alternations": 0, "region_bins": 0, "flagged": False}
    body = np.nonzero(pmf >= 0.05 * peak)[0]
    seg = pmf[body[0] : body[-1] + 1]
    if len(seg) < 4:
        return {"alternations": 0, "region_bins": int(len(seg)), "flagged": False}
    diffs = np.diff(seg)
    # Only count moves that are material relative to the local level, so the
    # gentle flanks of a smooth curve contribute nothing.
    significant = np.abs(diffs) >= 0.15 * np.maximum(seg[:-1], seg[1:])
    signs = np.sign(diffs) * significant
    signs = signs[signs != 0]
    alternations = int(np.sum(signs[:-1] * signs[1:] < 0)) if len(signs) > 1 else 0
    flagged = alternations >= 6 and alternations >= 0.5 * (len(seg) - 2)
    return {"alternations": alternations, "region_bins": int(len(seg)), "flagged": flagged}


def nominal_grid(
    lower_bound: float,
    upper_bound: float,
    cdf_size: int,
    zero_point: float | None,
) -> np.ndarray:
    """Nominal x-values for each of the Metaculus CDF slots.

    Metaculus evaluates the CDF at equally spaced *scaled* locations. For
    linear questions those map to a linear grid, but when ``zero_point`` is
    set the axis is log-like and the nominal values are spaced by the
    deriv_ratio formula from the Metaculus CDF docs. Evaluating a
    distribution on a plain linspace for those questions distorts the
    submitted CDF.
    """
    locations = np.linspace(0.0, 1.0, cdf_size)
    if zero_point is None:
        return lower_bound + (upper_bound - lower_bound) * locations
    deriv_ratio = (upper_bound - zero_point) / (lower_bound - zero_point)
    return lower_bound + (upper_bound - lower_bound) * (
        np.power(deriv_ratio, locations) - 1
    ) / (deriv_ratio - 1)


def cdf_triplet(cdf: list[float]) -> tuple[float, float, float]:
    return cdf[0], cdf[len(cdf) // 2], cdf[-1]


def log_numeric_cdf_sanity_checks(
    location_values: list[float],
    eval_grid: np.ndarray,
    cdf: list[float],
) -> None:
    first, _, last = cdf_triplet(cdf)
    if first > 0.98 and last - first < 0.02:
        distribution_below_first_x = (
            bool(location_values)
            and max(location_values) < float(eval_grid[0])
        )
        if distribution_below_first_x:
            logger.info(
                "sanity check: CDF is almost flat near 1.0 because distribution values are below the first x-value."
            )
        else:
            logger.warning(
                "sanity check warning: CDF is almost flat near 1.0 across the grid; check numeric units and bounds."
            )

    if not location_values:
        return

    representative_value = float(np.median(location_values))
    if float(eval_grid[0]) <= representative_value <= float(eval_grid[-1]):
        nearest_index = int(np.argmin(np.abs(eval_grid - representative_value)))
        logger.info(
            "sanity check cdf near representative value: x=%s cdf=%s",
            float(eval_grid[nearest_index]),
            cdf[nearest_index],
        )
        if abs(cdf[nearest_index] - 0.5) > 0.4:
            logger.warning(
                "sanity check warning: CDF near the representative value is far from 0.5; verify distribution shape and units."
            )


def _format_outcome_value(value: float, step: float) -> str:
    """Render an outcome value with only as many decimals as the bin step needs
    (integers for count questions, e.g. 0.1-spaced values for fine grids)."""
    if abs(step - round(step)) < 1e-9 and abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    decimals = max(0, min(6, -int(np.floor(np.log10(step))) + 1))
    return f"{value:.{decimals}f}"


def _format_bound(value: float) -> str:
    """Human-readable bound for the prompt: '1,000,000', never '1e+06'."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if numeric.is_integer() and abs(numeric) < 1e15:
        return f"{int(numeric):,}"
    text = f"{numeric:,.6f}".rstrip("0").rstrip(".")
    if text in ("", "0", "-0") and numeric != 0:
        return f"{numeric:g}"
    return text


# A distribution that puts less than this share of its mass inside the
# question's own scaled range is contradicting the question author, which is
# allowed but must be argued for rather than arrived at by accident.
MIN_UNARGUED_IN_RANGE_MASS = 0.40

# --- The declared answer-space witness ------------------------------------
# Every run states, in prose and before any pipeline transform touches it, how
# much of its mass falls below / inside / above the question's band. Those three
# numbers are the only description of a run's forecast that no later stage can
# rewrite, and they are UNIT-FREE relative to the band: a legitimate unit
# conversion preserves them exactly, a wrong one destroys them. That makes them
# the right witness against which to verify every transform we apply.
#
# Until Q44943 the pipeline never read them back. Run 2 declared
# P(< 3.9) = 0.022 roughly 140 lines above a JSON block that rendered to
# P(< 3.9) = 1.000, and the contradiction shipped.
ANSWER_SPACE_MARKER = "ANSWER_SPACE:"

# Largest per-bucket disagreement between what a run declared and what its own
# JSON renders to before we stop trusting the rendered curve. Measured on the
# Q44943 artifacts: the two healthy runs missed by 0.004 and 0.060, the
# corrupted run by 0.978. Anything in 0.15-0.25 separates them by more than an
# order of magnitude; 0.20 leaves the honest runs three times their observed
# error in headroom. Models state these to one or two decimals from memory, so
# the tolerance must absorb genuine sloppiness — it is a corruption detector,
# not a calibration check.
ANSWER_SPACE_TOLERANCE = 0.20


def parse_declared_answer_space(text: str) -> tuple[float, float, float] | None:
    """Pull a run's declared (below, in, above) answer-space split out of its
    response, or ``None`` when it never stated one.

    Reads the machine-readable ``ANSWER_SPACE:`` line first, then falls back to
    the free prose the prompt has always asked for. The fallback matters: the
    marker is new, older transcripts predate it, and a model that ignores the
    format must still be checkable. Returns probabilities normalised to sum to
    1 (models routinely state 0.02/0.80/0.18 style roundings)."""
    if not text:
        return None

    marker = re.search(
        r"ANSWER_SPACE\s*:\s*below\s*=\s*([0-9.]+)\s+in\s*=\s*([0-9.]+)\s+above\s*=\s*([0-9.]+)",
        text,
        re.IGNORECASE,
    )
    if marker:
        triple = tuple(float(g) for g in marker.groups())
    else:
        # Prose fallback. Q44943's three runs wrote this three different ways
        # ("P(below 3.9) ≈ **0.01**", "`P(outcome < 3.9%) = 0.022`",
        # "P(below 3.9) ≈ 0.03"), so match on the relation and take the last
        # number on the line rather than on any fixed layout.
        below = _last_probability_on_line(text, r"P\s*\(\s*(?:outcome\s*)?(?:below|<)")
        above = _last_probability_on_line(text, r"P\s*\(\s*(?:outcome\s*)?(?:above|>)")
        inside = _last_probability_on_line(
            text, r"P\s*\(\s*(?:outcome\s*)?(?:between|\d[\d.,]*\s*%?\s*(?:≤|<=))"
        )
        if below is None or above is None:
            return None
        if inside is None:
            inside = max(0.0, 1.0 - below - above)
        triple = (below, inside, above)

    if any(not np.isfinite(v) or v < 0 for v in triple):
        return None
    total = sum(triple)
    if total <= 0:
        return None
    return (triple[0] / total, triple[1] / total, triple[2] / total)


_INTERVAL_CASE = re.compile(r"Interval case\s*[:\-]?\s*\**\s*\(?([A-G](?:\s*\+\s*[A-G])*)\b", re.IGNORECASE)
_INTERVAL_CASE_LOOSE = re.compile(r"\bCase\s*\(?([A-G])\)?\s*[—\-:,]")


def parse_interval_case(text: str) -> str | None:
    """Which INTERVAL SIZING case(s) a run named ("C+D"), or None. Recorded in
    forecast.json so the choice can be audited against how wide the run came out."""
    if not text:
        return None
    match = _INTERVAL_CASE.search(text) or _INTERVAL_CASE_LOOSE.search(text)
    return re.sub(r"\s+", "", match.group(1)).upper() if match else None


def _last_probability_on_line(text: str, lead_pattern: str) -> float | None:
    """The last probability-looking number on the first line matching
    ``lead_pattern``. Percentages ('13%') are converted to fractions."""
    for line in text.splitlines():
        if not re.search(lead_pattern, line, re.IGNORECASE):
            continue
        numbers = re.findall(r"([0-9]*\.?[0-9]+)\s*(%?)", line)
        if not numbers:
            continue
        raw, percent = numbers[-1]
        try:
            value = float(raw)
        except ValueError:
            continue
        if percent:
            value /= 100.0
        if 0.0 <= value <= 1.0:
            return value
    return None


def rendered_answer_space(cdf: np.ndarray | list[float]) -> tuple[float, float, float]:
    """The (below, in, above) split a rendered CDF actually implies. The grid
    spans exactly the question's band, so this is read straight off the ends."""
    values = np.asarray(cdf, dtype=float)
    below = float(values[0])
    above = float(1.0 - values[-1])
    return below, max(0.0, 1.0 - below - above), above


def answer_space_disagreement(
    cdf: np.ndarray | list[float], declared: tuple[float, float, float] | None
) -> float | None:
    """Largest per-bucket gap between a run's declaration and its rendered CDF,
    or ``None`` when the run declared nothing to check against."""
    if declared is None:
        return None
    rendered = rendered_answer_space(cdf)
    return max(abs(r - d) for r, d in zip(rendered, declared))


def answer_space_blocks(
    lower_bound: float,
    upper_bound: float,
    units: str,
    open_lower_bound: bool,
    open_upper_bound: bool,
) -> tuple[str, str]:
    """Return (prompt_block, phase_4_check) describing the question's scaled range.

    The range is now stated unconditionally. Previously it reached the model
    only when a bound was CLOSED — as a hard "cannot exceed" constraint — and
    was suppressed entirely when both bounds were open, so on an open-bounded
    question the forecaster never learned the answer space existed. It could
    then hand back a distribution sitting almost entirely outside it and never
    notice: 44875 (Bluesky daily likers, range 1,000,000-1,100,000) submitted
    54.1% of its mass below the lower bound and 33.2% above the upper, leaving
    12.7% in range, with the bounds appearing nowhere in the prompt.

    An open bound is not an absent bound. The endpoints were chosen by someone
    who could observe the quantity's current level, so the band carries real
    information about where the outcome is expected to land — and it is the one
    anchor that survives a failed scrape of the resolution source, which is
    exactly when the forecaster needs it most.
    """
    lower_text = _format_bound(lower_bound)
    upper_text = _format_bound(upper_bound)
    unit_label = ""
    if units and not str(units).lower().startswith("not stated"):
        unit_label = f" {units}"

    lines = [
        "Answer space — this question is scaled over the range "
        f"{lower_text} to {upper_text}{unit_label}.",
    ]
    if open_lower_bound:
        lines.append(
            f"- The lower bound is OPEN: an outcome below {lower_text} is possible "
            "and is representable in your answer."
        )
    else:
        lines.append(f"- The outcome can not be lower than {lower_text}.")
    if open_upper_bound:
        lines.append(
            f"- The upper bound is OPEN: an outcome above {upper_text} is possible "
            "and is representable in your answer."
        )
    else:
        lines.append(f"- The outcome can not be higher than {upper_text}.")

    if not (open_lower_bound or open_upper_bound):
        # Both bounds closed: the range is a hard constraint, already stated
        # above, and the in-range share is 100% by construction.
        return "\n".join(lines), ""

    lines += [
        "",
        "Treat this range as EVIDENCE, not merely as output formatting. Whoever wrote "
        "the question chose these endpoints while able to observe the quantity's "
        "current level, so the band is informative about where the outcome is expected "
        "to land. Weigh it as you would any other evidence item: it is an informative "
        "prior, NOT a hard limit and NOT a substitute for your own analysis — questions "
        "do resolve outside their range, which is why the bound is open. Give it MORE "
        "weight when the research failed to retrieve the current level of the quantity "
        "(see the current state in the Forecasting Inputs block), because it is then the only anchor you have "
        "that did not depend on that retrieval succeeding. Give it LESS weight when you "
        "hold dated, on-metric measurements that disagree with it — but say so.",
    ]

    check = (
        f"- **Answer-space check.** State three probabilities that sum to 1: "
        f"P(outcome below {lower_text}), P(outcome between {lower_text} and "
        f"{upper_text}), P(outcome above {upper_text}). If the in-range share is under "
        f"{int(MIN_UNARGUED_IN_RANGE_MASS * 100)}%, you are asserting that the "
        f"question's own scaling band is wrong. That is sometimes correct — but state "
        f"it as a claim and justify it from dated, on-metric evidence, or else revisit "
        f"whether your interval is too wide or your centre is misplaced. Do not arrive "
        f"there silently.\n"
        f"  Then restate exactly those three numbers on a line of their own, in this "
        f"exact format, on one line, with no bold and no other text:\n"
        f"  {ANSWER_SPACE_MARKER} below=<p> in=<p> above=<p>\n"
        f"  This line is read mechanically and checked against the distribution your "
        f"final JSON actually produces. It is your own statement of where your mass "
        f"sits, so it is the reference the pipeline trusts if the two ever disagree — "
        f"emit it even when the three numbers are already written out above.\n"
    )
    return "\n".join(lines), check


def distribution_guidance_for_question(
    question_type: str,
    lower_bound: float,
    upper_bound: float,
    outcome_count: int,
    step: float,
    use_pmf: bool,
    open_upper_bound: bool,
    open_lower_bound: bool = False,
) -> tuple[str, str]:
    """Return (header_guidance, final_output_pmf_note) for the prompt.

    Discrete questions come in two flavours that need different handling:
    - count questions (small number of integer-spaced outcomes) are best
      expressed as a native PMF over those outcomes;
    - fine-resolution discrete questions (many sub-integer bins, e.g. a
      percentage reported to 0.1) are a continuum in disguise — a PMF over
      enumerated bins collapses into spikes, so we steer the model to the
      smooth ``components`` form instead. ``use_pmf`` encodes that choice.
    """
    if question_type != "discrete":
        return "", ""

    # Bin centres at the true spacing (NOT assuming unit-width integer bins).
    outcome_values = [lower_bound + (i + 0.5) * step for i in range(outcome_count)]
    if open_upper_bound and outcome_values:
        tail_label = f"{_format_outcome_value(outcome_values[-1] + step, step)}+"
    else:
        tail_label = ""
    # Show the lower tail too when that bound is open. Given only "16+", a model
    # invents its own lower label -- 46022's GPT-6 Astra wrote "-16 or less".
    if open_lower_bound and outcome_values:
        lower_tail_label = f"≤{_format_outcome_value(outcome_values[0] - step, step)}"
    else:
        lower_tail_label = ""
    value_text = ", ".join(
        _format_outcome_value(value, step) for value in outcome_values[:20]
    )
    if len(outcome_values) > 20:
        value_text += ", ..."
    if lower_tail_label:
        value_text = f"{lower_tail_label}, {value_text}"
    if tail_label:
        value_text += f", {tail_label}"
    tail_labels = [label for label in (lower_tail_label, tail_label) if label]

    if not use_pmf:
        # Fine-resolution discrete: render as a continuous distribution. No PMF
        # note, so the model returns smooth mixture components that evaluate to
        # a continuous CDF on the discrete grid instead of point-mass spikes.
        header = (
            "\nDiscrete (fine-resolution) guidance: the outcome is reported in steps "
            f"of {_format_outcome_value(step, step)} between {lower_bound:g} and "
            f"{upper_bound:g} ({outcome_count} possible values). Treat this as a "
            "continuous quantity and express it with the smooth `components` form; "
            "do NOT enumerate per-value probabilities."
        )
        return header, ""

    header = (
        "\nDiscrete/count guidance: this is a discrete question over outcome values "
        f"like: {value_text}. Prefer a native probability mass function over a "
        "continuous mixture."
    )
    pmf_note = (
        '- Because this is a discrete/count question, INSTEAD of "components" return '
        '{"distribution": {"type": "pmf", "params": {"values": [<outcome values>], '
        '"probabilities": [<floats>]}}} '
        f"using outcome values like: {value_text}. Probabilities must be nonnegative and "
        "will be normalized. Use the open-ended tail value(s) shown when the question has them. "
        + (
            "Every other value must be a plain number; the only allowed labels are "
            + " and ".join(f'"{label}"' for label in tail_labels) + ". "
            if tail_labels else "Every value must be a plain number. "
        )
        + "Prefer this pmf form for count questions. List CONSECUTIVE outcome values with no "
        "skips — include every value between the lowest and highest you consider plausible, "
        "even when its probability is tiny. Never coarsen to every 2nd or 5th value: a "
        "skipped value is treated as literally zero probability, not interpolated. "
        "A value that is physically impossible (below a count already reached) is simply "
        "left out of the list; no \"support\" is needed in the pmf form."
    )
    return header, pmf_note


def log_cdf_summary(label: str, cdf: list[float]) -> None:
    pmf = np.diff(np.array(cdf, dtype=float), prepend=0.0, append=1.0)
    logger.info(
        "%s %s",
        label,
        {
            "cdf_first_middle_last": cdf_triplet(cdf),
            "pmf_first_values": np.round(pmf[: min(10, len(pmf))], 4).tolist(),
            "tail_mass_after_last_grid": round(float(pmf[-1]), 4),
        },
    )


class NumericDefaults:
    DEFAULT_CDF_SIZE = 201
    DEFAULT_INBOUND_OUTCOME_COUNT = DEFAULT_CDF_SIZE - 1
    MAX_NUMERIC_PMF_VALUE = 0.2

    @classmethod
    def get_max_pmf_value(cls, cdf_size: int, include_wiggle_room: bool = True) -> float:
        inbound_outcome_count = cdf_size - 1
        normal_cap = cls.MAX_NUMERIC_PMF_VALUE * (
            cls.DEFAULT_INBOUND_OUTCOME_COUNT / inbound_outcome_count
        )
        if include_wiggle_room:
            return normal_cap * 0.95
        else:
            return normal_cap


class Percentile(BaseModel):
    percentile: float = Field(
        description="A number between 0 and 1 (e.g. '90% of people are age 60 or younger' translates to '0.9')",
    )
    value: float = Field(
        description="The number matching the percentile (e.g. '90% of people are age 60 or younger' translates to '60')",
    )

    @model_validator(mode="after")
    def validate_percentile(self: Percentile) -> Percentile:
        if self.percentile < 0 or self.percentile > 1:
            raise ValueError(
                f"Percentile must be between 0 and 1, but was {self.percentile}"
            )
        if np.isnan(self.percentile):
            raise ValueError(f"Percentile must be a number, but was {self.percentile}")
        return self


class NumericDistribution(BaseModel):
    declared_percentiles: list[Percentile]
    open_upper_bound: bool
    open_lower_bound: bool
    upper_bound: float
    lower_bound: float
    zero_point: float | None
    cdf_size: int | None = None
    standardize_cdf: bool = True
    strict_validation: bool = True
    is_date: bool = False

    @model_validator(mode="after")
    def validate_percentiles(self: NumericDistribution) -> NumericDistribution:
        percentiles = self.declared_percentiles
        self._check_percentiles_increasing()
        self._check_log_scaled_fields()

        if not self.strict_validation:
            return self

        self._check_percentile_spacing()

        if self.standardize_cdf:
            self._check_too_far_from_bounds(percentiles)
        if self.standardize_cdf and len(percentiles) == self.cdf_size:
            self._check_distribution_too_tall(percentiles)

        self.declared_percentiles = self._check_and_update_repeating_values(percentiles)
        return self

    def _check_percentiles_increasing(self) -> None:
        percentiles = self.declared_percentiles
        for i in range(len(percentiles) - 1):
            if percentiles[i].percentile >= percentiles[i + 1].percentile:
                raise ValueError("Percentiles must be in strictly increasing order")
            if percentiles[i].value > percentiles[i + 1].value:
                raise ValueError("Values must be in strictly increasing order")
        if len(percentiles) < 2:
            raise ValueError("NumericDistribution must have at least 2 percentiles")

    def _check_percentile_spacing(self) -> None:
        percentiles = self.declared_percentiles
        for i in range(len(percentiles) - 1):
            if abs(percentiles[i + 1].percentile - percentiles[i].percentile) < 5e-05:
                raise ValueError(
                    f"Percentiles at indices {i} and {i+1} are too close. CDF must be increasing by at least 5e-05 at every step. "
                    f"{percentiles[i].percentile} and {percentiles[i+1].percentile} "
                    f"at values {percentiles[i].value} and {percentiles[i+1].value}. "
                    "One possible reason is that your prediction is mostly or completely out of the upper/lower "
                    "bound range thus assigning very little probability to any one x-axis value."
                )

    def _check_log_scaled_fields(self) -> None:
        if self.zero_point is not None and self.lower_bound <= self.zero_point:
            raise ValueError(
                f"Lower bound {self.lower_bound} is less than or equal to the zero point {self.zero_point}. "
                "Lower bound must be greater than the zero point."
            )

        for percentile in self.declared_percentiles:
            if self.zero_point is not None and percentile.value < self.zero_point:
                raise ValueError(
                    f"Percentile value {percentile.value} is less than the zero point {self.zero_point}. "
                    "Determining probability less than zero point is currently not supported."
                )

    def _check_and_update_repeating_values(
        self, percentiles: list[Percentile]
    ) -> list[Percentile]:
        unique_value_count = Counter(percentile.value for percentile in percentiles)
        final_percentiles = []
        for percentile in percentiles:
            value = percentile.value
            count = unique_value_count[value]
            repeated_value = count > 1
            value_in_bounds = self.lower_bound < value < self.upper_bound
            value_above_bound = value >= self.upper_bound
            value_below_bound = value <= self.lower_bound
            epsilon = 1e-10
            if not repeated_value:
                final_percentiles.append(percentile)
            elif value_in_bounds:
                greater_epsilon = 1e-6
                modification = (1 - percentile.percentile) * greater_epsilon
                final_percentiles.append(
                    Percentile(
                        value=value - modification,
                        percentile=percentile.percentile,
                    )
                )
            elif value_above_bound:
                modification = epsilon * percentile.percentile
                final_percentiles.append(
                    Percentile(
                        value=self.upper_bound + modification,
                        percentile=percentile.percentile,
                    )
                )
            elif value_below_bound:
                modification = epsilon * (1 - percentile.percentile)
                final_percentiles.append(
                    Percentile(
                        value=self.lower_bound - modification,
                        percentile=percentile.percentile,
                    )
                )
            else:
                raise ValueError(
                    f"Unexpected state: value {value} is repeated {count} times. Bound is {self.lower_bound} and {self.upper_bound}"
                )
        return final_percentiles

    def _check_too_far_from_bounds(self, percentiles: list[Percentile]) -> None:
        max_to_min_range = self.upper_bound - self.lower_bound

        wiggle_percent = 0.25
        wiggle_room = max_to_min_range * wiggle_percent
        upper_bound_plus_wiggle_room = self.upper_bound + wiggle_room
        lower_bound_minus_wiggle_room = self.lower_bound - wiggle_room
        percentiles_within_bounds_plus_wiggle_room = [
            percentile
            for percentile in percentiles
            if lower_bound_minus_wiggle_room
            <= percentile.value
            <= upper_bound_plus_wiggle_room
        ]
        if len(percentiles_within_bounds_plus_wiggle_room) == 0:
            all_above_upper = all(
                percentile.value > upper_bound_plus_wiggle_room
                for percentile in percentiles
            )
            all_below_lower = all(
                percentile.value < lower_bound_minus_wiggle_room
                for percentile in percentiles
            )

            if (all_above_upper and self.open_upper_bound) or (
                all_below_lower and self.open_lower_bound
            ):
                return

            raise ValueError(
                f"No declared percentiles are within the range of the question +/- {wiggle_percent * 100}%. "
                f"Lower bound: {self.lower_bound}, upper bound: {self.upper_bound}. "
                f"Percentiles: {percentiles}"
            )

        max_to_min_range_buffer = max_to_min_range * 2
        percentiles_far_exceeding_bounds = []
        for percentile in percentiles:
            too_low_on_closed_side = (
                (not self.open_lower_bound)
                and percentile.value < self.lower_bound - max_to_min_range_buffer
            )
            too_high_on_closed_side = (
                (not self.open_upper_bound)
                and percentile.value > self.upper_bound + max_to_min_range_buffer
            )
            if too_low_on_closed_side or too_high_on_closed_side:
                percentiles_far_exceeding_bounds.append(percentile)

        if len(percentiles_far_exceeding_bounds) > 0:
            raise ValueError(
                "Some declared percentiles are far exceeding the bounds of the question. "
                f"Lower bound: {self.lower_bound}, upper bound: {self.upper_bound}. "
                f"Percentiles: {percentiles_far_exceeding_bounds}"
            )

    def _check_distribution_too_tall(self, cdf: list[Percentile]) -> None:
        if len(cdf) != self.cdf_size:
            raise ValueError(
                f"CDF size is not the same as the declared percentiles. CDF size: {len(cdf)}, declared percentiles: {self.cdf_size}"
            )
        cap = NumericDefaults.get_max_pmf_value(len(cdf), include_wiggle_room=False)

        for i in range(len(cdf) - 1):
            pmf_value = cdf[i + 1].percentile - cdf[i].percentile
            if pmf_value > cap:
                raise ValueError(
                    f"Distribution is too concentrated. The probability mass between "
                    f"values {cdf[i].value} and {cdf[i + 1].value} is {pmf_value:.4f}, "
                    f"which exceeds the maximum allowed of {cap:.4f}."
                )

    def get_cdf(self) -> list[Percentile]:
        """
        Turns a list of percentiles into a full distribution (201 points, if numeric, otherwise based on discrete values)
        between upper and lower bound (taking into account probability assigned above and below the bounds)
        that is compatible with Metaculus questions.
        """
        cdf_size = self.cdf_size or NumericDefaults.DEFAULT_CDF_SIZE
        continuous_cdf = []
        cdf_xaxis = []
        cdf_eval_locations = [i / (cdf_size - 1) for i in range(cdf_size)]
        for l in cdf_eval_locations:
            continuous_cdf.append(self._get_cdf_at(l))
            cdf_xaxis.append(self._cdf_location_to_nominal_location(l))

        if self.standardize_cdf:
            continuous_cdf = self._standardize_cdf(continuous_cdf)

        percentiles = [
            Percentile(value=value, percentile=percentile)
            for value, percentile in zip(cdf_xaxis, continuous_cdf)
        ]
        assert len(percentiles) == cdf_size

        return percentiles

    @classmethod
    def _percentile_list_to_dict(
        cls, percentiles: list[Percentile], multiply_by_100: bool
    ) -> dict[float, float]:
        return {
            (
                percentile.percentile * 100
                if multiply_by_100
                else percentile.percentile
            ): percentile.value
            for percentile in percentiles
        }

    @classmethod
    def _dict_to_percentile_list(
        cls, percentile_dict: dict[float, float], divide_by_100: bool
    ) -> list[Percentile]:
        return [
            Percentile(
                percentile=percentile / 100 if divide_by_100 else percentile,
                value=value,
            )
            for percentile, value in percentile_dict.items()
        ]

    def _add_explicit_upper_lower_bound_percentiles(
        self,
        input_percentiles: list[Percentile],
    ) -> list[Percentile]:
        open_upper_bound = self.open_upper_bound
        open_lower_bound = self.open_lower_bound
        range_max = self.upper_bound
        range_min = self.lower_bound

        return_percentiles = self._percentile_list_to_dict(
            input_percentiles, multiply_by_100=True
        )
        percentile_max = max(percentile for percentile in return_percentiles.keys())
        percentile_min = min(percentile for percentile in return_percentiles.keys())
        range_size = abs(range_max - range_min)
        buffer = 1 if range_size > 100 else 0.01 * range_size

        for percentile, value in list(return_percentiles.items()):
            if not open_lower_bound and value <= range_min + buffer:
                return_percentiles[percentile] = range_min + buffer
            if not open_upper_bound and value >= range_max - buffer:
                return_percentiles[percentile] = range_max - buffer

        if open_upper_bound:
            if range_max > return_percentiles[percentile_max]:
                halfway_between_max_and_100th_percentile = 100 - (
                    0.5 * (100 - percentile_max)
                )
                return_percentiles[halfway_between_max_and_100th_percentile] = range_max
        else:
            return_percentiles[100] = range_max

        if open_lower_bound:
            if range_min < return_percentiles[percentile_min]:
                halfway_between_min_and_0th_percentile = 0.5 * percentile_min
                return_percentiles[halfway_between_min_and_0th_percentile] = range_min
        else:
            return_percentiles[0] = range_min

        sorted_return_percentiles = dict(sorted(return_percentiles.items()))

        return_list = self._dict_to_percentile_list(
            sorted_return_percentiles, divide_by_100=True
        )
        return return_list

    def _nominal_location_to_cdf_location(self, nominal_value: float) -> float:
        range_max = self.upper_bound
        range_min = self.lower_bound
        zero_point = self.zero_point

        if zero_point is not None:
            deriv_ratio = (range_max - zero_point) / (range_min - zero_point)
            if nominal_value == zero_point:
                nominal_value += 1e-10
            unscaled_location = (
                np.log(
                    (nominal_value - range_min) * (deriv_ratio - 1)
                    + (range_max - range_min)
                )
                - np.log(range_max - range_min)
            ) / np.log(deriv_ratio)
        else:
            unscaled_location = (nominal_value - range_min) / (range_max - range_min)
        return float(unscaled_location)

    def _get_cdf_at(self, cdf_location: float) -> float:
        bounded_percentiles = self._add_explicit_upper_lower_bound_percentiles(
            self.declared_percentiles
        )
        cdf_location_to_percentile_mapping: list[tuple[float, float]] = []
        for percentile in bounded_percentiles:
            height = percentile.percentile
            location = self._nominal_location_to_cdf_location(percentile.value)
            cdf_location_to_percentile_mapping.append((location, height))
        previous = cdf_location_to_percentile_mapping[0]
        for i in range(1, len(cdf_location_to_percentile_mapping)):
            current = cdf_location_to_percentile_mapping[i]
            epsilon = 1e-10
            if previous[0] - epsilon <= cdf_location <= current[0] + epsilon:
                result = previous[1] + (current[1] - previous[1]) * (
                    cdf_location - previous[0]
                ) / (current[0] - previous[0])
                if np.isnan(result):
                    raise ValueError(f"Result is NaN for cdf location {cdf_location}")
                return result
            previous = current
        raise ValueError(f"CDF location Input {cdf_location} cannot be found")

    def _standardize_cdf(self, cdf: list[float] | np.ndarray) -> list[float]:
        """
        See documentation: https://metaculus.com/api/#:~:text=CDF%20generation%20details in the
            "CDF generation details and examples" section
        """
        lower_open = self.open_lower_bound
        upper_open = self.open_upper_bound

        scale_lower_to = 0 if lower_open else cdf[0]
        scale_upper_to = 1.0 if upper_open else cdf[-1]
        rescaled_inbound_mass = scale_upper_to - scale_lower_to

        def apply_minimum(F: float, location: float) -> float:
            rescaled_F = (F - scale_lower_to) / rescaled_inbound_mass
            if lower_open and upper_open:
                return 0.988 * rescaled_F + 0.01 * location + 0.001
            elif lower_open:
                return 0.989 * rescaled_F + 0.01 * location + 0.001
            elif upper_open:
                return 0.989 * rescaled_F + 0.01 * location
            return 0.99 * rescaled_F + 0.01 * location

        for i, value in enumerate(cdf):
            cdf[i] = apply_minimum(value, i / (len(cdf) - 1))

        pmf = np.diff(cdf, prepend=0, append=1)
        cap = NumericDefaults.get_max_pmf_value(len(cdf))

        def cap_pmf(scale: float) -> np.ndarray:
            return np.concatenate(
                [pmf[:1], np.minimum(cap, scale * pmf[1:-1]), pmf[-1:]]
            )

        def capped_sum(scale: float) -> float:
            return float(cap_pmf(scale).sum())

        lo = hi = scale = 1.0
        while capped_sum(hi) < 1.0:
            hi *= 1.2
        for _ in range(100):
            scale = 0.5 * (lo + hi)
            s = capped_sum(scale)
            if s < 1.0:
                lo = scale
            else:
                hi = scale
            if s == 1.0 or (hi - lo) < 2e-5:
                break
        pmf = cap_pmf(scale)
        pmf[1:-1] *= (cdf[-1] - cdf[0]) / pmf[1:-1].sum()
        cdf = np.cumsum(pmf)[:-1]

        cdf = np.round(cdf, 10)
        return cdf.tolist()

    def _cdf_location_to_nominal_location(self, cdf_location: float) -> float:
        range_max = self.upper_bound
        range_min = self.lower_bound
        zero_point = self.zero_point

        if zero_point is None:
            scaled_location = range_min + (range_max - range_min) * cdf_location
        else:
            deriv_ratio = (range_max - zero_point) / (range_min - zero_point)
            scaled_location = range_min + (range_max - range_min) * (
                deriv_ratio**cdf_location - 1
            ) / (deriv_ratio - 1)
        if np.isnan(scaled_location):
            raise ValueError(f"Scaled location is NaN for cdf location {cdf_location}")
        return scaled_location


# ---------------------------------------------------------------------------
# Mixture validation / guardrails
#
# Every continuous forecast is treated as a weighted mixture of smooth
# single-family components (a single family is just a 1-component mixture).
# These guardrails guarantee the submitted curve is always valid, smooth, and
# in-bounds no matter what the model returns. The layers, in order:
#   1. per-component validation (known family, present & finite params, builds)
#   2. self-consistency check (stated 90% CI vs the params' actual CI) — warn
#   3. weight normalisation, dropping negligible components, cap at MAX
#   4. minimum-width floor — makes interpolation-style spikes impossible
#   5. merge of near-duplicate same-family humps (spurious multimodality)
#   6. a broad-normal fallback if nothing survives
# ---------------------------------------------------------------------------

# Anti-spike: no component may be narrower than MIN_SCALE_BINS grid cells (or
# MIN_SCALE_RANGE_FLOOR of the range, whichever is larger) -- enough to stop a
# unit slip (sd 0.01 on a range of millions) from making a needle. The per-cell
# Metaculus cap itself is enforced by the final standardisation, not here.
# This floor was 2% of the range until 2026-10-24: on Q46412 (NVDA record,
# $39 range) it widened "the record stands at 238.96" from sd 0.15-0.5 to 0.78,
# spreading the likeliest outcome over ~$3, half of it on impossible values.
# MIN_SCALE_FRACTION stays as a ceiling so no question gets a WIDER floor than
# before (a 24-outcome discrete grid would otherwise get 1.5 whole outcomes).
MIN_SCALE_FRACTION = 0.02
MIN_SCALE_BINS = 1.5
MIN_SCALE_RANGE_FLOOR = 0.003
# Absolute floor on a lognormal's log-scale spread (sigma is unitless).
MIN_LOG_SIGMA = 0.03
# Components rated less likely than this are negligible: their weight goes to
# the nearest kept component. Was 5% with the weight spread over every
# component, which on Q46513 (2026-10-29) deleted an 11-seat scenario (0.9%)
# and moved its mass toward the middle; a 1% tail scenario is a real claim.
COMPONENT_WEIGHT_FLOOR = 0.005
# Sanity limit only. Was 3 ("parsimony"), enforced by keeping the three
# heaviest: Q46513's run listed 7, 8, 9, 10 and 11 seats and lost 10 and 11,
# 12% of its forecast, with nothing checking what was cut. Discrete outcomes
# (seat counts, vote tallies) legitimately need one component each; spurious
# humps are handled by the near-duplicate merge below.
MAX_COMPONENTS = 8
# Same-family components whose centres sit within this fraction of the range
# of each other are merged (the model inventing spurious multimodality).
COMPONENT_MERGE_FRACTION = 0.05

_COMPONENT_FAMILIES = {
    "normal", "skew_normal", "student_t", "lognormal", "log_normal",
    "gamma", "truncated_normal", "beta",
}


def _validate_component(family: str, params: dict) -> tuple[bool, str]:
    """A component is valid if its family is known, its params are finite, and
    ``build_distribution`` can actually construct it (which enforces positivity
    of scales, ordering of bounds, presence of required keys, etc.)."""
    if family not in _COMPONENT_FAMILIES:
        return False, f"unknown family {family!r}"
    for key, value in params.items():
        if isinstance(value, (int, float)) and not np.isfinite(float(value)):
            return False, f"non-finite param {key}"
    try:
        build_distribution({"type": family, "params": params})
    except KeyError as exc:
        return False, f"missing param {exc}"
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        return False, str(exc)
    return True, ""


def _component_center(family: str, params: dict) -> float | None:
    # Kept as a thin alias: the merge tolerance below compares component
    # centres, and it inherited the same parameter-bag bug (two truncated
    # normals were compared on the average of their means and bounds).
    return component_center(family, params)


def _check_component_ci(
    family: str, params: dict, implied_90ci, notes: list[str]
) -> None:
    """Warn (don't reject) when the model's stated 90% CI for a component
    disagrees badly with the CI its own parameters actually imply — a sign it
    picked numbers that don't match its reasoning."""
    if not (isinstance(implied_90ci, (list, tuple)) and len(implied_90ci) == 2):
        return
    try:
        stated_lo, stated_hi = float(implied_90ci[0]), float(implied_90ci[1])
        dist = build_distribution({"type": family, "params": params})
        real_lo, real_hi = float(dist.ppf(0.05)), float(dist.ppf(0.95))
    except Exception:
        return
    stated_w, real_w = abs(stated_hi - stated_lo), abs(real_hi - real_lo)
    if stated_w <= 0 or real_w <= 0:
        return
    ratio = max(stated_w, real_w) / max(min(stated_w, real_w), 1e-9)
    if ratio > 2.0:
        notes.append(
            f"component '{family}' stated 90% CI {list(implied_90ci)} disagrees with "
            f"its parameters' CI [{real_lo:.3g}, {real_hi:.3g}]"
        )


def _apply_width_floor(family: str, params: dict, min_scale: float) -> dict:
    """Clamp a component's spread up to ``min_scale`` so it can never collapse
    into a spike. Family-specific because each family parameterises width
    differently."""
    q = dict(params)
    if family == "normal":
        key = "std" if "std" in q else "sd"
        q[key] = max(float(q[key]), min_scale)
    elif family in ("skew_normal", "student_t"):
        q["scale"] = max(float(q["scale"]), min_scale)
    elif family == "truncated_normal":
        key = "sd" if "sd" in q else "std"
        q[key] = max(float(q[key]), min_scale)
    elif family in ("lognormal", "log_normal"):
        median = float(q["median"]) if "median" in q else float(np.exp(q["mu"]))
        # The anti-spike requirement is nominal: no component narrower than
        # ``min_scale``, which for a lognormal means sigma >= min_scale / median.
        # MIN_LOG_SIGMA is only the fallback for a median that cannot supply that
        # ratio. It used to be combined with max(), which silently widened every
        # question whose range is small next to its level -- on 45412 (range $2T
        # around a $40.7T level) it pushed sigma 0.0042 -> 0.03, a 7x widening
        # that pushed 41% of the run's mass off the grid and got the run dropped.
        floor = MIN_LOG_SIGMA
        if median > 0 and np.isfinite(median):
            floor = min(min_scale / median, 0.5)
        q["sigma"] = max(float(q["sigma"]), floor)
    elif family == "gamma":
        mean = float(q["mean"])
        if min_scale > 0:
            # std = mean / sqrt(shape) >= min_scale  ->  shape <= (mean/min_scale)^2
            q["shape"] = min(float(q["shape"]), (mean / min_scale) ** 2)
    # beta and any other family fall back to the final standardisation cap.
    return q


def _merge_components(components: list[dict], merge_tol: float) -> list[dict]:
    """Combine same-family components whose centres are within ``merge_tol`` by
    weight-averaging their parameters and summing their weights."""
    merged: list[dict] = []
    for comp in sorted(
        components,
        key=lambda c: (c["family"], c["center"] if c["center"] is not None else 0.0),
    ):
        target = None
        for existing in merged:
            if (
                existing["family"] == comp["family"]
                and existing["center"] is not None
                and comp["center"] is not None
                and abs(existing["center"] - comp["center"]) <= merge_tol
            ):
                target = existing
                break
        if target is None:
            merged.append(dict(comp))
            continue
        wa, wb = target["weight"], comp["weight"]
        wt = wa + wb or 1.0
        for key, value in target["params"].items():
            other = comp["params"].get(key)
            if isinstance(value, (int, float)) and isinstance(other, (int, float)):
                target["params"][key] = (value * wa + other * wb) / wt
        target["weight"] = wa + wb
        target["center"] = (target["center"] * wa + comp["center"] * wb) / wt
    return merged


def _nearest(components: list[dict], comp: dict) -> dict:
    """The component whose centre is closest to ``comp``'s (the heaviest when
    centres are unknown)."""
    if comp["center"] is None:
        return max(components, key=lambda c: c["weight"])
    return min(
        components,
        key=lambda c: abs(c["center"] - comp["center"]) if c["center"] is not None else float("inf"),
    )


def _renormalize(components: list[dict]) -> None:
    total = sum(c["weight"] for c in components) or 1.0
    for c in components:
        c["weight"] /= total


def build_mixture_spec_from_components(
    components: list, geometry: dict
) -> tuple[dict | None, list[str]]:
    """Turn the model's raw component list into a validated mixture spec.

    Returns ``(spec, notes)``. ``spec`` is ``None`` when nothing survives
    validation, signalling the caller to use the fallback. ``notes`` records
    every guardrail that fired, for the transcript/logs.
    """
    notes: list[str] = []
    lower, upper = geometry["lower_bound"], geometry["upper_bound"]
    rng = abs(upper - lower) or 1.0
    cell = rng / max(int(geometry.get("cdf_size") or 201) - 1, 1)
    min_scale = min(MIN_SCALE_FRACTION * rng,
                    max(MIN_SCALE_BINS * cell, MIN_SCALE_RANGE_FLOOR * rng))
    merge_tol = COMPONENT_MERGE_FRACTION * rng

    clean: list[dict] = []
    for raw in components:
        if not isinstance(raw, dict):
            notes.append("dropped a component that was not an object")
            continue
        family, params = _component_family_and_params(raw)
        try:
            weight = float(raw.get("weight", 1.0))
        except (TypeError, ValueError):
            weight = -1.0
        if not np.isfinite(weight) or weight < 0:
            notes.append(f"dropped component '{family}' with invalid weight")
            continue
        ok, reason = _validate_component(family, params)
        if not ok:
            notes.append(f"dropped component '{family}': {reason}")
            continue
        _check_component_ci(family, params, raw.get("implied_90ci"), notes)
        clean.append({
            "family": family,
            "params": dict(params),
            "weight": weight,
            "center": _component_center(family, params),
        })

    if not clean:
        return None, notes

    _renormalize(clean)

    # Negligible components hand their weight to the nearest kept component,
    # so the mass stays where the model put it instead of being spread over
    # every component.
    kept = [c for c in clean if c["weight"] >= COMPONENT_WEIGHT_FLOOR]
    if not kept:
        kept = [max(clean, key=lambda c: c["weight"])]
    dropped = [c for c in clean if not any(c is k for k in kept)]
    for comp in dropped:
        _nearest(kept, comp)["weight"] += comp["weight"]
    if dropped:
        notes.append(
            f"folded {len(dropped)} negligible component(s) "
            f"(<{COMPONENT_WEIGHT_FLOOR:.1%} weight) into their nearest neighbour"
        )
    # Over the sanity limit: fold the lightest component into its nearest
    # neighbour, one at a time -- never delete probability outright.
    folded = 0
    while len(kept) > MAX_COMPONENTS:
        lightest = min(kept, key=lambda c: c["weight"])
        kept = [c for c in kept if c is not lightest]
        _nearest(kept, lightest)["weight"] += lightest["weight"]
        folded += 1
    if folded:
        notes.append(f"folded {folded} component(s) to stay within {MAX_COMPONENTS}")
    _renormalize(kept)

    # Anti-spike width floor.
    for comp in kept:
        widened = _apply_width_floor(comp["family"], comp["params"], min_scale)
        if widened != comp["params"]:
            notes.append(f"widened component '{comp['family']}' up to the minimum scale")
            comp["params"] = widened
            comp["center"] = _component_center(comp["family"], widened)

    # Merge near-duplicate humps.
    before = len(kept)
    kept = _merge_components(kept, merge_tol)
    if len(kept) < before:
        notes.append(f"merged {before - len(kept)} near-duplicate component(s)")
    _renormalize(kept)

    spec = {
        "type": "mixture",
        "components": [
            {"type": c["family"], "params": c["params"], "weight": c["weight"]}
            for c in kept
        ],
    }
    try:
        build_distribution(spec)
    except Exception as exc:  # pragma: no cover - defensive
        notes.append(f"assembled mixture failed to build ({exc}); using fallback")
        return None, notes
    return spec, notes


def _fallback_mixture_spec(geometry: dict) -> dict:
    """A broad, safe normal spanning the question range — used when a run's
    components are all unsalvageable."""
    lower, upper = geometry["lower_bound"], geometry["upper_bound"]
    rng = abs(upper - lower) or 1.0
    return {"type": "normal", "params": {"mean": lower + 0.5 * rng, "std": 0.25 * rng}}


def _extract_final_json_object(response: str) -> dict:
    """Return the LAST decodable JSON object in ``response``.

    The prompt asks for the forecast JSON as "the very last thing you write",
    after several phases of prose — so the object we want is the last one, and
    anything brace-shaped before it is commentary.

    This replaces ``re.findall(r"\\{.*\\}", response, re.DOTALL)[-1]``, which
    could never do that job: ``.*`` is greedy under DOTALL, so findall always
    returned exactly ONE span — first ``{`` in the reply to last ``}`` — and
    indexing ``[-1]`` picked that same poisoned span. Any brace in the prose
    swallowed the real JSON along with everything between them. On Q45197 and
    Q45362 (2026-08-13) the GPT runs echoed the prompt's own ``"params": { ... }``
    template in their write-ups; all three runs then failed to parse, the
    ensemble emptied, and both questions abstained instead of submitting.

    ``raw_decode`` is the fix because it parses ONE value and reports where it
    ended, so a brace that opens junk fails locally instead of consuming the
    rest of the reply. The same scanner is used in research/pipeline.py and
    query_maker.py; the only difference here is that we keep scanning to the end
    rather than stopping at the first hit.

    "Last" is the tie-break, not the test: a run that appends a brace-shaped
    afterword to a correct forecast would beat position alone, so a trailing
    object only wins if nothing better is on offer. Preference goes to the last
    object that actually carries a forecast key.
    """
    decoder = json.JSONDecoder()
    objects: list[dict] = []
    index = response.find("{")
    while index != -1:
        try:
            value, end = decoder.raw_decode(response, index)
        except json.JSONDecodeError:
            # Not the start of a well-formed value — advance one brace and retry.
            index = response.find("{", index + 1)
            continue
        if isinstance(value, dict):
            objects.append(value)
            # Skip past what we just consumed: a nested object inside this one is
            # never the final answer, and re-decoding it would be wasted work.
            index = response.find("{", end)
        else:
            index = response.find("{", index + 1)
    if not objects:
        raise ValueError(f"Could not extract JSON from LLM response: {response[:300]}")
    for candidate in reversed(objects):
        if candidate.get("components") or candidate.get("distribution"):
            return candidate
    return objects[-1]


def parse_numeric_response(response: str) -> tuple[dict, str]:
    """Parse the model's final JSON into ({'kind': ..., ...}, reasoning).

    Supported forms:
    - {"components": [{family, params, weight, ...}, ...]} (mixture — preferred)
    - {"distribution": {"type": ..., "params": ...}} (single family = 1-component mixture)
    - {"distribution": {"type": "pmf", ...}} (discrete count questions)
    """
    try:
        parsed = json.loads(response)
        if not isinstance(parsed, dict):
            raise json.JSONDecodeError("not an object", response, 0)
    except json.JSONDecodeError:
        parsed = _extract_final_json_object(response)

    reasoning = str(parsed.get("reasoning") or parsed.get("reasoning_summary") or "")

    spec = parsed.get("distribution")
    # Optional hard limits, top level (or inside "distribution" for a pmf).
    # Kept raw here; numeric_response_to_raw_cdf validates and applies them.
    support = parsed.get("support")
    if support is None and isinstance(spec, dict):
        support = spec.get("support")
    extra = {"support": support} if support is not None else {}

    components = parsed.get("components")
    if isinstance(components, list) and components:
        return {"kind": "mixture", "components": components, **extra}, reasoning

    if isinstance(spec, dict):
        if spec.get("type") == "pmf":
            pmf = spec.get("params") or {k: v for k, v in spec.items() if k not in ("type", "support")}
            return {"kind": "pmf", "pmf": pmf, **extra}, reasoning
        family = spec.get("type")
        params = spec.get("params") or {k: v for k, v in spec.items() if k not in ("type", "support")}
        return (
            {"kind": "mixture", "components": [{"family": family, "params": params, "weight": 1.0}],
             **extra},
            reasoning,
        )

    raise ValueError(
        f"LLM response missing 'components'/'distribution'. Keys present: {list(parsed.keys())}"
    )


# ---------------------------------------------------------------------------
# Aggregation across runs
# ---------------------------------------------------------------------------

def _strictly_increasing(values: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    ramp = np.arange(len(values)) * epsilon
    return values + ramp


def quantile_average_cdfs(cdfs: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    """Average run CDFs in quantile space (horizontal averaging).

    Averaging quantiles preserves each run's spread instead of flattening the
    consensus the way PMF averaging does when runs disagree on location.
    Operates in grid-index space, which equals Metaculus's scaled-location
    space for both linear and log-scaled questions.

    Out-of-bound probability mass (cdf[0] > 0 below an open lower bound,
    cdf[-1] < 1 above an open upper bound) is averaged separately and
    recomposed afterwards. Quantile-inverting the full CDF directly would
    clamp that tail mass onto the first/last grid cell, which showed up on
    Metaculus as a huge spurious spike at the extreme.

    ``weights`` (one per run, default equal) weight both the out-of-bound
    masses and the quantile positions: the ensemble's Opus share
    (forecasters.base.run_weights).
    """
    if len(cdfs) == 1:
        return cdfs[0]
    weights = [1.0] * len(cdfs) if weights is None else list(weights)

    size = len(cdfs[0])
    xs = np.arange(size, dtype=float)
    # Levels run from 0 to 1 INCLUSIVE. With the endpoints left out, the mass
    # between the outermost level and 0 or 1 (1/(4*size) of the in-grid shape)
    # had no position to spread over and landed in a single grid cell: Q46308
    # (2026-10-20) submitted a 0.12% spike at 608k with nothing after it.
    levels = np.linspace(0.0, 1.0, 4 * size + 1)

    lower_masses: list[float] = []
    upper_masses: list[float] = []
    conditionals: list[np.ndarray] = []
    conditional_weights: list[float] = []
    for cdf, weight in zip(cdfs, weights):
        clean = np.maximum.accumulate(np.clip(np.asarray(cdf, dtype=float), 0.0, 1.0))
        lower_masses.append(float(clean[0]))
        upper_masses.append(float(1.0 - clean[-1]))
        span = float(clean[-1] - clean[0])
        # A run with (near) no mass on the grid has no shape to contribute. Its
        # OPINION still counts — that opinion is precisely "the answer is off the
        # grid", which is carried by the lower/upper masses above and is a
        # legitimate claim against an open bound. But its conditional shape is
        # undefined, and substituting a uniform ramp (as this did previously)
        # injects a flat smear into the shape average, degrading every other
        # run's spread. Contribute the mass, abstain from the shape.
        if span > 1e-9:
            conditionals.append((clean - clean[0]) / span)
            conditional_weights.append(weight)

    average_lower = float(np.average(lower_masses, weights=weights))
    average_upper = float(np.average(upper_masses, weights=weights))
    if not conditionals:
        # Every run is off-grid. There is no shape information anywhere, so the
        # only honest in-grid curve is the uniform one.
        conditionals = [np.linspace(0.0, 1.0, size)]
        conditional_weights = [1.0]

    average_positions = np.zeros_like(levels)
    total_weight = float(sum(conditional_weights))
    for conditional, weight in zip(conditionals, conditional_weights):
        positions = np.interp(levels, _strictly_increasing(conditional), xs)
        # The endpoints are where the run's in-grid shape starts and stops:
        # the last cell still at 0 and the first cell at 1. interp cannot find
        # the start (level 0 always maps to cell 0, however long the curve
        # stays flat), so both are read off the curve directly.
        positions[0] = float(np.searchsorted(conditional, 0.0, side="right") - 1)
        positions[-1] = float(min(np.searchsorted(conditional, 1.0, side="left"), size - 1))
        average_positions += weight * positions
    average_positions /= total_weight

    average_positions = np.maximum.accumulate(average_positions)
    average_conditional = np.interp(
        xs,
        _strictly_increasing(average_positions),
        levels,
        left=0.0,
        right=1.0,
    )
    average_conditional = np.clip(np.maximum.accumulate(average_conditional), 0.0, 1.0)
    average_conditional[0] = 0.0
    average_conditional[-1] = 1.0

    return average_lower + (1.0 - average_lower - average_upper) * average_conditional


def aggregate_run_cdfs(cdfs: list[np.ndarray], use_pmf: bool,
                       weights: list[float] | None = None) -> np.ndarray:
    """Count questions (true PMFs over a handful of point masses) average in
    PMF space; everything else — including fine-resolution discrete questions
    rendered as smooth distributions — averages quantiles to preserve per-run
    spread instead of flattening the consensus."""
    arrays = [np.asarray(cdf, dtype=float) for cdf in cdfs]
    if use_pmf:
        all_pmfs = np.diff(np.stack(arrays), prepend=0.0, axis=1)
        mean_pmf = np.average(all_pmfs, axis=0, weights=weights)
        return np.clip(np.cumsum(mean_pmf), 0.0, 1.0)
    return quantile_average_cdfs(arrays, weights)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

# Fine-resolution (sub-integer step) discrete questions with more outcomes than
# this are treated as a continuum (smooth mixture): the model cannot enumerate
# hundreds of sub-integer values, so a sparse PMF would render as point-mass
# spikes (the "staircase"). Tunable.
MAX_PMF_OUTCOMES = 30

# Genuine integer-count questions (step == 1) use the native PMF up to this many
# outcomes regardless of MAX_PMF_OUTCOMES. The submission grid step equals the
# outcome step here, so a *full-support* PMF cannot staircase — but the MODEL
# can still emit coarser-than-grid support (44798: every 2nd score), which
# combs after PMF-space averaging; ``repair_coarse_pmf_run_cdfs`` handles that
# case rather than this routing constant (do not re-tune it: 30 → staircase
# 2026-06-24 ↔ 100 → open-bound spike 2026-06-26). A full-support integer PMF
# tapers cleanly at the bounds. The continuous path, by contrast, sets
# cdf[0] = CDF(lower_bound), which collapses the ENTIRE lower tail of a smooth
# family into the single `<lower` cell — a tall boundary spike whenever the
# median sits within a few sigma of an open bound (e.g. a rig count near 559 on
# an open floor of 550). The cap keeps the enumeration burden sane; wider counts
# fall back to continuous, where the median is usually far from either bound.
MAX_PMF_INTEGER_OUTCOMES = 100


def _discrete_outcome_count(
    scaling: dict, lower_bound: float, upper_bound: float
) -> int:
    """Number of inbound outcomes for a discrete question, from the most
    reliable source available. Prefer Metaculus's explicit count; then the
    length of the supplied grid; only then fall back to the integer span.

    The integer-span fallback assumes unit-width bins, so it is a last resort:
    using it for a sub-integer grid yields the wrong ``cdf_size`` and therefore
    the wrong number of submitted points."""
    count = scaling.get("inbound_outcome_count")
    if isinstance(count, int) and count > 0:
        return count
    continuous_range = scaling.get("continuous_range")
    if isinstance(continuous_range, (list, tuple)) and len(continuous_range) >= 2:
        return len(continuous_range) - 1
    return max(1, int(round(upper_bound - lower_bound)))


def build_numeric_prompt(question_details: dict, summary_report: str) -> tuple[str, dict]:
    """Return (prompt, question_geometry) for a numeric/discrete question."""
    today = datetime.datetime.now().strftime("%Y-%m-%d")
    question_type = question_details["type"]
    scaling = question_details["scaling"]
    open_upper_bound = question_details.get("open_upper_bound", scaling.get("open_upper_bound", False))
    open_lower_bound = question_details.get("open_lower_bound", scaling.get("open_lower_bound", False))
    unit_of_measure = question_details.get("unit") or "Not stated (please infer this)"
    upper_bound = scaling["range_max"]
    lower_bound = scaling["range_min"]
    zero_point = scaling.get("zero_point")
    if question_type == "discrete":
        outcome_count = _discrete_outcome_count(scaling, lower_bound, upper_bound)
        cdf_size = outcome_count + 1
        step = (upper_bound - lower_bound) / outcome_count
        # Genuine integer-count questions (step == 1) read best as a native PMF:
        # it tapers cleanly at the bounds and never staircases. Fine-resolution
        # (sub-integer step) grids are a continuum in disguise — a sparse PMF
        # over many values would spike, so steer those to the smooth mixture.
        # The continuous path collapses a smooth family's whole lower tail into
        # the first cell (cdf[0] = CDF(lower)), so an integer count whose median
        # sits near an open bound must stay on the PMF path to avoid a spurious
        # boundary spike.
        step_is_integer = abs(step - round(step)) < 1e-9
        use_pmf = outcome_count <= MAX_PMF_OUTCOMES or (
            step_is_integer and outcome_count <= MAX_PMF_INTEGER_OUTCOMES
        )
    else:
        cdf_size = 201
        outcome_count = cdf_size - 1
        step = (upper_bound - lower_bound) / outcome_count
        use_pmf = False

    answer_space_block, answer_space_check = answer_space_blocks(
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        units=unit_of_measure,
        open_lower_bound=open_lower_bound,
        open_upper_bound=open_upper_bound,
    )

    guidance_header, pmf_note = distribution_guidance_for_question(
        question_type=question_type,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        outcome_count=outcome_count,
        step=step,
        use_pmf=use_pmf,
        open_upper_bound=open_upper_bound,
        open_lower_bound=open_lower_bound,
    )

    prompt = NUMERIC_PROMPT_TEMPLATE.format(
        title=question_details["title"],
        today=today,
        background=question_details["description"],
        resolution_criteria=question_details["resolution_criteria"],
        fine_print=question_details["fine_print"],
        summary_report=summary_report,
        answer_space_block=answer_space_block,
        answer_space_check=answer_space_check,
        distribution_guidance=guidance_header,
        discrete_pmf_note=pmf_note,
        units=unit_of_measure,
    )
    geometry = {
        "question_type": question_type,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "zero_point": zero_point,
        "open_lower_bound": open_lower_bound,
        "open_upper_bound": open_upper_bound,
        "cdf_size": cdf_size,
        "outcome_count": outcome_count,
        "step": step,
        "use_pmf": use_pmf,
    }
    return prompt, geometry


def _attach_support(parsed: dict, spec: dict, unit_scale: float) -> str | None:
    """Validate a run's hard limits, convert them with the run's unit scale and
    attach them to ``spec`` when the run's own distribution mostly lies inside.

    ``parsed["support"]`` is overwritten with what was actually applied (None
    when ignored), so the record carries one truth. Returns a note for the run's
    record, or None when the run set no limits."""
    support, problem = parse_support(parsed.get("support"))
    if problem:
        parsed["support"] = None
        return f"support ignored: {problem}"
    if support is None:
        parsed.pop("support", None)
        return None
    if unit_scale != 1.0:
        support = {k: (v * unit_scale if v is not None else None) for k, v in support.items()}
    shown = "[{}, {}]".format(
        "-inf" if support["min"] is None else f"{support['min']:g}",
        "inf" if support["max"] is None else f"{support['max']:g}",
    )
    try:
        kept = support_mass(spec, support)
    except Exception as exc:  # noqa: BLE001 - a bad support never sinks the run
        parsed["support"] = None
        return f"support {shown} ignored: {exc}"
    if kept < SUPPORT_MIN_KEPT_MASS:
        parsed["support"] = None
        return (f"support {shown} ignored: only {kept:.0%} of the run's own distribution "
                f"lies inside it (needs {SUPPORT_MIN_KEPT_MASS:.0%})")
    spec["support"] = support
    parsed["support"] = support
    return f"support {shown} applied: cut {1 - kept:.1%} of the run's mass outside it"


def numeric_response_to_raw_cdf(
    response: str,
    geometry: dict,
    grid: np.ndarray,
    *,
    force_unit_scale: float | None = None,
) -> tuple[np.ndarray, dict, str, str, bool]:
    """Convert one run's response into a raw CDF on the grid.

    Returns (raw_cdf, parsed_forecast, reasoning, unit_note, used_fallback).
    ``used_fallback`` is True when none of the run's components survived
    validation and a broad-normal was substituted — the caller logs that loudly
    against the run's model rather than letting it pass silently.

    ``force_unit_scale`` pins the unit conversion instead of detecting it. The
    caller uses ``force_unit_scale=1.0`` to re-render a run untransformed when
    the answer-space witness says the detected conversion broke it.
    """
    parsed, reasoning = parse_numeric_response(response)
    question_type = geometry["question_type"]
    open_upper_bound = geometry["open_upper_bound"]
    open_lower_bound = geometry["open_lower_bound"]

    if parsed["kind"] == "pmf":
        spec = {"type": "pmf", "params": parsed["pmf"]}
        support_note = _attach_support(parsed, spec, 1.0)
        raw_cdf = np.asarray(pmf_spec_to_cdf(spec, grid))
        parsed["spec"] = spec
        # Guard against the staircase/comb failure: a PMF whose distinct values
        # are far coarser than the grid resolution produces point-mass spikes.
        # This fires for count questions too (44798: a step-2 support on a
        # step-1 grid combed the ensemble average) — the old `not use_pmf`
        # gate assumed integer-grid PMFs always arrive with full support.
        values, _ = _parse_pmf_params(parsed["pmf"])
        outcome_count = geometry.get("outcome_count") or len(grid)
        if len(set(values)) * 3 < outcome_count:
            logger.warning(
                "sanity check warning: discrete question got a coarse PMF "
                "(%d distinct values over %d grid bins); this renders as "
                "point-mass spikes — repair_coarse_pmf_run_cdfs will fill "
                "corroborated gaps before aggregation.",
                len(set(values)), outcome_count,
            )
        parsed["unit_scale"] = 1.0
        unit_note = "PMF over outcome values; no unit conversion applied."
        if support_note:
            unit_note += f" | {support_note}"
        return raw_cdf, parsed, reasoning, unit_note, False

    # Mixture of smooth families (a single family is a 1-component mixture).
    #
    # Normalise units BEFORE any guardrail runs. The model often expresses a
    # money/population quantity in millions while the Metaculus grid is in raw
    # units; detect that up front and rescale every component into canonical
    # raw units. This keeps the width floor (derived from the raw question
    # range) and the component parameters in the SAME units, so the floor can
    # never be applied across a unit mismatch. The CDF is then evaluated on the
    # raw grid directly — no later x/1e6 step.
    if force_unit_scale is not None:
        unit_scale = float(force_unit_scale)
    else:
        unit_scale = detect_component_unit_scale(
            parsed["components"],
            grid,
            open_upper_bound=open_upper_bound,
            open_lower_bound=open_lower_bound,
        )
    if unit_scale != 1.0:
        components = [_rescale_raw_component(c, unit_scale) for c in parsed["components"]]
        unit_note = (
            f"Detected a unit mismatch: component centres sat off the Metaculus "
            f"grid by a clean factor of {unit_scale:g}. Rescaled every component "
            f"parameter x{unit_scale:g} into the grid's units before applying guardrails."
        )
    else:
        components = parsed["components"]
        unit_note = (
            "Unit conversion forced to 1.0 by the caller."
            if force_unit_scale is not None
            else "Metaculus grid and distribution parameters appear to use the same units."
        )

    spec, notes = build_mixture_spec_from_components(components, geometry)
    used_fallback = spec is None
    if spec is None:
        spec = _fallback_mixture_spec(geometry)
        notes = notes + ["all components invalid; fell back to a broad normal"]
    # ONE rescaled truth. The rescaled components are what produced the spec, so
    # they are what the record must carry. Writing the spec while leaving
    # ``parsed["components"]`` at its pre-rescale values is what let Q44943's
    # forecast.json ship `components.mean = 4.31` next to `spec.mean = 0.431` —
    # a record that contradicts itself cannot be audited, and every reviewer of
    # that incident had to reconstruct which half was real.
    parsed["components"] = components
    parsed["spec"] = spec
    parsed["unit_scale"] = unit_scale
    if not used_fallback:
        _assert_spec_matches_components(spec, components, geometry)
    if question_type == "discrete" and geometry.get("use_pmf", True):
        # Only a concern for genuine count questions; fine-resolution discrete
        # questions are expected to use a continuous mixture by design.
        logger.warning(
            "sanity check warning: count question used a continuous mixture; prefer pmf."
        )
    # Hard limits go on last: they cut the mixture the guardrails produced.
    support_note = _attach_support(parsed, spec, unit_scale)
    raw_cdf = np.asarray(spec_to_cdf(spec, grid))
    if notes:
        unit_note = unit_note + " | guardrails: " + "; ".join(notes)
    if support_note:
        unit_note += f" | {support_note}"
    return raw_cdf, parsed, reasoning, unit_note, used_fallback


def _assert_spec_matches_components(
    spec: dict, components: list, geometry: dict
) -> None:
    """Hard-fail when the spec that will be rendered does not describe the same
    components the record carries.

    Scope, stated plainly: this does NOT catch a wrong unit conversion — after
    the fix above, a bad rescale corrupts both halves identically and they still
    agree. What it catches is a *split-brain record*, the Q44943 symptom where
    ``spec`` and ``components`` were written from different sources and the
    artifact could no longer be audited. The guardrails in
    ``build_mixture_spec_from_components`` may drop, merge, cap and widen
    components, all of which keep every surviving centre inside the hull of the
    input centres, so the tolerance below only has to absorb the one guardrail
    that can move a centre at all (the gamma width floor). A record that
    disagrees with itself is a bug in this file, not a bad forecast: raising
    drops the single run rather than shipping something unreadable."""
    input_centers = [
        c for c in (
            component_center(*_component_family_and_params(raw))
            for raw in components if isinstance(raw, dict)
        ) if c is not None
    ]
    spec_centers = spec_center_values(spec)
    if not input_centers or not spec_centers:
        return
    tol = abs(geometry["upper_bound"] - geometry["lower_bound"]) or 1.0
    lo, hi = min(input_centers) - tol, max(input_centers) + tol
    stray = [c for c in spec_centers if not (lo <= c <= hi)]
    if stray:
        raise ValueError(
            f"spec/components disagree: rendered centres {stray} fall outside the "
            f"component centres {input_centers} widened by one question range "
            f"([{lo:g}, {hi:g}]); refusing to build a self-contradicting record"
        )


_NUMERIC_REPAIR_INSTRUCTION = (
    "End your reply with ONLY the final JSON object described above: a top-level "
    '"components" list with one item per distinct scenario, each with "family", "params" (matching that '
    'family exactly), and "weight", plus an optional top-level "support" '
    '({"min": <number or null>, "max": <number or null>}) for hard physical limits. '
    'For a discrete/count question, use the "pmf" form instead. Do not output percentile lists.'
)


def _make_numeric_validator(geometry: dict):
    """Validator for the repair retry: the response must parse into a pmf or into
    at least one buildable mixture component. Catches both 'no JSON' and 'JSON
    but every component is junk' before they degrade silently to a broad normal."""

    def _validate(response: str) -> str | None:
        try:
            parsed, _ = parse_numeric_response(response)
        except Exception as exc:  # noqa: BLE001 - any parse failure is a repair signal
            return f"could not parse forecast JSON: {exc}"
        _support, support_problem = parse_support(parsed.get("support"))
        if support_problem:
            return (f'"support" is malformed ({support_problem}); use '
                    '{"min": <number or null>, "max": <number or null>} or leave it out')
        if parsed["kind"] == "pmf":
            # Check the values here, not only at render time: a value the
            # parser cannot read used to pass as "valid" and then drop the run
            # with no repair attempt (46022, GPT-6 Astra's "-16 or less").
            try:
                values, probabilities = _parse_pmf_params(parsed["pmf"])
            except (TypeError, ValueError) as exc:
                return (f"pmf values must be plain numbers (or the tail labels shown "
                        f"in the prompt): {exc}")
            if not values or len(values) != len(probabilities):
                return "pmf needs matching, nonempty values and probabilities lists"
            return None
        spec, _notes = build_mixture_spec_from_components(parsed["components"], geometry)
        if spec is None:
            return "no valid distribution components"
        return None

    return _validate


MIN_IN_GRID_MASS = 0.02


def _cdf_is_degenerate_off_grid(
    raw_cdf: np.ndarray, declared: tuple[float, float, float] | None
) -> bool:
    """True when a run's rendered curve is flat across the entire grid AND the
    run's own words do not back that up.

    A flat curve — all mass below the lower bound (CDF ~1 everywhere) or above
    the upper bound (CDF ~0 everywhere) — carries no shape information about the
    grid. Averaged into the ensemble it becomes a uniform ramp that smears the
    consensus (the 44218 SPR failure), so it must not be blended in blind.

    But flat is not automatically wrong. Both bounds are frequently OPEN, and a
    model that confidently forecasts far above an open upper bound is making a
    legitimate, possibly correct claim. Dropping it would delete a good run.
    So the curve alone cannot decide: we corroborate against ``declared``, the
    run's own pre-transform statement of where its mass sits.

      - declared agrees the mass is off that edge -> the model means it -> KEEP.
      - declared says otherwise -> something between the model's reasoning and
        this curve corrupted it -> off-grid, hand back to the caller.
      - nothing declared -> no corroboration available -> off-grid. Conservative
        by design: an uncorroborated flat curve is indistinguishable from a
        broken one, and on a closed-bound question it cannot be legitimate at
        all because the grid covers every possible outcome.

    The witness is the right corroborator precisely because no pipeline stage
    can rewrite it. The previous version asked the run's own location
    *parameters* — which the unit rescaler had just overwritten. On Q44943 that
    let the corrupted value ``hi = 10.0`` veto this very check and keep a run
    with 100% of its mass below the floor."""
    if len(raw_cdf) < 2:
        return False
    first, last = float(raw_cdf[0]), float(raw_cdf[-1])
    if last - first >= MIN_IN_GRID_MASS:
        return False  # the distribution varies across the grid -> informative
    all_below = first > 1.0 - MIN_IN_GRID_MASS  # mass piled at/under the lower bound
    all_above = last < MIN_IN_GRID_MASS         # mass entirely above the upper bound
    if not (all_below or all_above):
        return False
    if declared is not None:
        declared_below, _declared_in, declared_above = declared
        if all_below and declared_below > 0.9:
            return False  # the model says so too
        if all_above and declared_above > 0.9:
            return False
    return True


async def get_numeric_gpt_prediction(
    question_details: dict,
    num_runs: int,
    summary_report: str,
    raw_research: str | None = None,
) -> ForecastResult:
    title = question_details["title"]
    prompt, geometry = build_numeric_prompt(question_details, summary_report)
    grid = nominal_grid(
        geometry["lower_bound"],
        geometry["upper_bound"],
        geometry["cdf_size"],
        geometry["zero_point"],
    )

    raw_prompt = None
    if raw_research:
        # Same question geometry, different research view — geometry depends
        # only on the question metadata.
        raw_prompt, _ = build_numeric_prompt(
            question_details, f"{RAW_RESEARCH_NOTE}\n\n{raw_research}"
        )
    # Numeric/discrete may have their own brief forecasters (NUMERIC_FORECASTER_MODELS).
    pool = list(NUMERIC_FORECASTER_MODELS) or None
    run_prompts, models = heterogeneous_run_setup(num_runs, prompt, raw_prompt, pool)
    if models is None:
        models = pool   # no raw-research run: the numeric pool alone (None = default)

    runs = await gather_forecast_runs(
        prompt,
        num_runs,
        "numeric-forecast",
        models=models,
        run_prompts=run_prompts,
        validate=_make_numeric_validator(geometry),
        repair_instruction=_NUMERIC_REPAIR_INSTRUCTION,
    )

    raw_cdfs: list[np.ndarray] = []
    kept_records: list[dict] = []
    comments: list[str] = []
    transcripts: list[str] = []
    run_values: list[dict] = []
    ensemble: list[dict] = []
    stage_events: list[str] = []

    def note_event(message: str, *args) -> None:
        """Log AND persist. Q44943 emitted exactly the right warning from
        log_numeric_cdf_sanity_checks and shipped anyway, because a log line in
        an overnight batch is a line nobody reads. Anything worth warning about
        belongs in the artifact."""
        logger.warning(message, *args)
        stage_events.append(message % args if args else message)

    def keep_dropped_transcript(run, reason: str) -> None:
        """Persist a dropped run's raw reply into runs.md.

        Dropped runs used to be discarded whole: runs.md held the prompt and the
        failure line, and the text the model actually produced existed nowhere.
        On Q45197/Q45362 that left the abstain undiagnosable from the artifacts —
        the reason had to be reverse-engineered from a JSON decoder's column
        offsets. A reply that broke the parser is exactly the reply worth
        keeping."""
        transcripts.append(
            f"**Model: {run.model}** — DROPPED (not aggregated)\n"
            f"Reason: {reason}\n\n"
            f"{run.transcript}"
        )

    for run in runs:
        record = {"model": run.model, "valid": run.valid, "repaired": run.repaired}
        if run.backup_for:
            record["backup_for"] = run.backup_for
        if not run.valid:
            note_event(
                "[ensemble] numeric run (%s) dropped — unparseable forecast: %s",
                run.model, run.error,
            )
            record["dropped"] = True
            record["error"] = run.error
            keep_dropped_transcript(run, str(run.error))
            ensemble.append(record)
            continue
        try:
            raw_cdf, parsed, reasoning, unit_note, used_fallback = numeric_response_to_raw_cdf(
                run.response, geometry, grid
            )
        except Exception as exc:
            # One malformed run must not sink the question; drop it and lean on
            # the others. If every run fails, a fallback is built below.
            note_event("dropping unparseable numeric run (%s): %s", run.model, exc)
            record["dropped"] = True
            record["error"] = str(exc)
            keep_dropped_transcript(run, f"{type(exc).__name__}: {exc}")
            ensemble.append(record)
            continue
        record["used_fallback"] = used_fallback

        # --- The witness ------------------------------------------------
        # Compare the curve we are about to submit against the run's own
        # pre-transform statement of where its mass sits. Costs no model call,
        # and is the only check in this loop whose input no pipeline stage can
        # have rewritten.
        declared = parse_declared_answer_space(run.response)
        record["declared_answer_space"] = list(declared) if declared else None
        record["interval_case"] = parse_interval_case(run.response)
        if declared is None:
            logger.info(
                "[ensemble] numeric run (%s) declared no answer-space split; "
                "reconciliation unavailable for this run.", run.model,
            )
        disagreement = answer_space_disagreement(raw_cdf, declared)
        if disagreement is not None and disagreement > ANSWER_SPACE_TOLERANCE:
            record["answer_space_disagreement"] = round(disagreement, 4)
            applied_scale = float(parsed.get("unit_scale", 1.0))
            recovered = False
            if applied_scale != 1.0:
                # A transform ran and the run no longer matches itself. Undo it
                # and re-render: the model's own numbers are far likelier to be
                # right than our inference about them.
                try:
                    alt = numeric_response_to_raw_cdf(
                        run.response, geometry, grid, force_unit_scale=1.0
                    )
                except Exception as exc:
                    note_event(
                        "[ensemble] numeric run (%s) failed to re-render untransformed: %s",
                        run.model, exc,
                    )
                else:
                    alt_disagreement = answer_space_disagreement(alt[0], declared)
                    if (
                        alt_disagreement is not None
                        and alt_disagreement <= ANSWER_SPACE_TOLERANCE
                    ):
                        note_event(
                            "[ensemble] numeric run (%s): the x%g unit conversion "
                            "contradicted the run's own answer-space check (max gap "
                            "%.3f vs tolerance %.2f); reverted it and re-rendered "
                            "(gap now %.3f). Keeping the untransformed run.",
                            run.model, applied_scale, disagreement,
                            ANSWER_SPACE_TOLERANCE, alt_disagreement,
                        )
                        raw_cdf, parsed, reasoning, unit_note, used_fallback = alt
                        record["unit_rescale_reverted"] = applied_scale
                        record["used_fallback"] = used_fallback
                        record["answer_space_disagreement"] = round(alt_disagreement, 4)
                        recovered = True
            if not recovered:
                note_event(
                    "[ensemble] numeric run (%s) dropped — its rendered distribution "
                    "contradicts its own answer-space check by %.3f (tolerance %.2f): "
                    "declared %s, rendered %s.",
                    run.model, disagreement, ANSWER_SPACE_TOLERANCE,
                    tuple(round(v, 3) for v in declared),
                    tuple(round(v, 3) for v in rendered_answer_space(raw_cdf)),
                )
                record["dropped"] = True
                record["self_contradictory"] = True
                keep_dropped_transcript(
                    run,
                    f"rendered distribution contradicts its own answer-space check "
                    f"by {disagreement:.3f} (tolerance {ANSWER_SPACE_TOLERANCE:.2f})",
                )
                ensemble.append(record)
                continue

        # A run whose entire distribution lies off the grid, and whose own words
        # do not claim it should be, is uninformative — standardisation would
        # turn it into a near-uniform ramp that smears the ensemble.
        if _cdf_is_degenerate_off_grid(raw_cdf, declared):
            note_event(
                "[ensemble] numeric run (%s) is entirely off-grid and uncorroborated "
                "by its own answer-space check (flat CDF across the whole grid; unit "
                "conversion: %s); dropping it as uninformative.",
                run.model, unit_note,
            )
            record["dropped"] = True
            record["off_grid"] = True
            keep_dropped_transcript(
                run,
                f"entirely off-grid and uncorroborated by its own answer-space "
                f"check (unit conversion: {unit_note})",
            )
            ensemble.append(record)
            continue
        if used_fallback:
            # Parseable JSON but no usable components — make the broad-normal
            # substitution visible and attributable instead of silent (con 1).
            note_event(
                "[ensemble] numeric run (%s) had no valid components; used a broad-normal fallback.",
                run.model,
            )
        if parsed.get("support"):
            record["support"] = parsed["support"]  # as applied (after any unit fix)
        ensemble.append(record)
        logger.info("question title: %s", title)
        logger.info("model: %s | grid x first/last: %s %s", run.model, float(grid[0]), float(grid[-1]))
        logger.info("unit conversion: %s", unit_note)
        logger.info("run forecast: %s", json.dumps(parsed, default=str)[:600])
        log_cdf_summary("raw run distribution summary:", raw_cdf.tolist())
        log_numeric_cdf_sanity_checks(_run_location_values(parsed), grid, raw_cdf.tolist())

        raw_cdfs.append(raw_cdf)
        kept_records.append(record)
        transcripts.append(run.transcript)
        run_values.append(parsed)
        repaired_note = " (repaired)" if run.repaired else ""
        if run.backup_for:
            repaired_note += f" (backup for {short_model_name(run.backup_for)})"
        comments.append(
            f"**Model: {run.model}**{repaired_note}\n"
            f"Forecast: {json.dumps(parsed, default=str)[:800]}\n"
            f"Unit conversion: {unit_note}\n\n"
            f"{reasoning}"
        )

    if len(raw_cdfs) < len(runs):
        note_event(
            "[ensemble] numeric ensemble reduced to N-%d: %d of %d run(s) survived "
            "validation.", len(runs) - len(raw_cdfs), len(raw_cdfs), len(runs),
        )

    if not raw_cdfs:
        # Every run was unusable — unparseable, entirely off-grid, or in
        # contradiction with its own stated answer-space split. Abstain rather
        # than submit a meaningless broad-normal: a flat guess scores worse than
        # no forecast, and an all-unusable ensemble means we have no signal.
        note_event(
            "all %d numeric run(s) for %r were unusable (unparseable, entirely "
            "off-grid, or self-contradictory); abstaining — no forecast will be "
            "submitted.",
            len(runs), title,
        )
        comment = (
            "No usable forecast: every run was unparseable, placed its entire "
            "distribution off the question grid, or rendered a distribution that "
            "contradicted its own answer-space check. Abstaining rather than "
            "submitting a meaningless distribution.\n\n"
            + "\n".join(f"- {event}" for event in stage_events)
        )
        return ForecastResult(
            forecast=None,
            comment=comment,
            prompt=prompt,
            run_transcripts=transcripts,
            run_values=run_values,
            extra={
                "geometry": geometry,
                "ensemble": ensemble,
                "abstained": True,
                "stage_events": stage_events,
            },
        )

    # Coarse-support repair (44798): a pmf run that skipped grid values gets
    # its mass spread over the skipped bins — but only bins some other run
    # considers possible — BEFORE averaging, so a step-2 support cannot comb
    # the ensemble. No-op for full-support pmfs and mixture runs.
    raw_cdfs, repair_notes = repair_coarse_pmf_run_cdfs(raw_cdfs, run_values, grid)
    for i, note in enumerate(repair_notes):
        if note is None:
            continue
        note_event("[ensemble] numeric run (%s): %s", kept_records[i]["model"], note)
        kept_records[i]["coarse_support_repaired"] = True
        comments[i] += f"\n\n_Post-parse repair: {note}._"

    weights = run_weights([record["model"] for record in kept_records],
                          NUMERIC_FORECASTER_WEIGHTS or None)
    aggregated = aggregate_run_cdfs(raw_cdfs, geometry["use_pmf"], weights)

    standardizer = NumericDistribution(
        declared_percentiles=[
            Percentile(
                percentile=0.01,
                value=geometry["lower_bound"]
                + 0.001 * (geometry["upper_bound"] - geometry["lower_bound"]),
            ),
            Percentile(
                percentile=0.99,
                value=geometry["lower_bound"]
                + 0.999 * (geometry["upper_bound"] - geometry["lower_bound"]),
            ),
        ],
        open_upper_bound=geometry["open_upper_bound"],
        open_lower_bound=geometry["open_lower_bound"],
        upper_bound=geometry["upper_bound"],
        lower_bound=geometry["lower_bound"],
        zero_point=None,
        cdf_size=None,
        standardize_cdf=False,
        strict_validation=False,
    )
    final_cdf: list[float] = standardizer._standardize_cdf(aggregated.tolist())
    # The number of submitted points must equal the question's grid size
    # (inbound_outcome_count + 1 for discrete, 201 for numeric). Fail loudly
    # rather than post a wrong-length CDF that Metaculus would reject.
    if len(final_cdf) != geometry["cdf_size"]:
        raise ValueError(
            f"final CDF has {len(final_cdf)} points but the question grid "
            f"expects {geometry['cdf_size']}; refusing to submit."
        )
    logger.info("aggregated from %d run(s)", len(raw_cdfs))
    log_cdf_summary("final standardized distribution summary:", final_cdf)

    # Shape audit on exactly what will be submitted. Warn-only (legitimate
    # combs exist for parity-structured outcomes), but the verdict is persisted
    # to forecast.json — a log line alone goes unread in an overnight batch.
    comb = comb_check(final_cdf) if geometry["use_pmf"] else None
    if comb and comb["flagged"]:
        note_event(
            "sanity check warning: submitted distribution looks comb-shaped "
            "(%d material alternations over %d central bins); check the runs' "
            "pmf supports and the repair notes.",
            comb["alternations"], comb["region_bins"],
        )

    aggregation_label = "PMF-averaged" if geometry["use_pmf"] else "quantile-averaged"
    final_comment_sections = [
        f"## Rationale {i+1}\n{comment}" for i, comment in enumerate(comments)
    ]
    # Stage events lead the comment. Q44943 shipped because the one warning that
    # mattered existed only in a log nobody reads overnight; anything that
    # changed which runs were used belongs where the forecast is read.
    events_section = (
        "**Pipeline events:**\n"
        + "\n".join(f"- {event}" for event in stage_events)
        + "\n\n"
        if stage_events else ""
    )
    final_comment = (
        f"Aggregated CDF ({aggregation_label} across {len(raw_cdfs)} runs): "
        f"`{str(final_cdf)[:100]}...`\n\n"
        + events_section
        + "\n\n".join(final_comment_sections)
    )

    extra = {"geometry": geometry, "ensemble": ensemble, "stage_events": stage_events,
             "weights": [{"model": r["model"], "weight": round(w, 4)} for r, w in zip(kept_records, weights)]}
    if comb is not None:
        extra["comb_check"] = comb
    return ForecastResult(
        forecast=final_cdf,
        comment=final_comment,
        prompt=prompt,
        run_transcripts=transcripts,
        run_values=run_values,
        extra=extra,
    )


def _run_location_values(parsed: dict) -> list[float]:
    if parsed["kind"] == "pmf":
        values, _ = _parse_pmf_params(parsed["pmf"])
        return values
    return spec_center_values(parsed["spec"])
