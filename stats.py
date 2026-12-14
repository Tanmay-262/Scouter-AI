"""Deterministic data cleaning, salary normalisation, skill grounding, and market statistics."""

from collections import Counter
from datetime import datetime, timezone
import re

from config import (
    CONFIDENCE_HIGH_MIN,
    CONFIDENCE_MEDIUM_MIN,
    FX_AS_OF,
    FX_PER_USD,
    MIN_DISCLOSED_PAY_FOR_DIRECTIONAL,
    NON_SKILL_TITLES,
    OUTLOOK_COMPETITIVE_MIN_SCORE,
    OUTLOOK_HARD_TO_FILL_SCORE,
    OUTLOOK_HIGH_EMPLOYER_CONCENTRATION,
    OUTLOOK_HIGH_VOLUME,
    OUTLOOK_MIN_RELEVANT_POSTINGS,
    OUTLOOK_RECENCY_MULTIPLIER,
    SKILL_ALIASES,
    SUPPORTED_COUNTRIES,
)
from schemas import (
    BatchFailure,
    CleanPosting,
    CleaningStats,
    ConfidenceTag,
    DroppedPostingSample,
    EmployerCount,
    InsightStat,
    MarketStats,
    OutlookLabel,
    PostingSkills,
    RawPosting,
    SearchPlan,
    SkillCount,
)

_STOPWORDS = {"the", "and", "for", "of", "in", "to", "a", "an", "with", "on", "at"}
_TITLE_MODIFIERS = {
    "senior",
    "junior",
    "sr",
    "jr",
    "lead",
    "principal",
    "staff",
    "intern",
    "remote",
    "hybrid",
    "ii",
    "iii",
    "iv",
}

# Build lowercase variant -> canonical skill map once at import time.
_ALIAS_TO_CANONICAL: dict[str, str] = {}
for canonical, variants in SKILL_ALIASES.items():
    _ALIAS_TO_CANONICAL[canonical.lower()] = canonical
    for variant in variants:
        _ALIAS_TO_CANONICAL[variant.lower()] = canonical


def normalise_text(text: str) -> str:
    """Lowercase and collapse non-alphanumeric characters to single spaces."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _repost_key(posting: RawPosting) -> tuple[str, str, str]:
    return (
        normalise_text(posting.title),
        normalise_text(posting.company),
        normalise_text(posting.location),
    )


def dedupe_postings(raw_postings: list[RawPosting]) -> tuple[list[RawPosting], int, int]:
    """Deduplicate by Adzuna ID first, then by normalised (title, company, location)."""
    seen_ids: set[str] = set()
    id_unique: list[RawPosting] = []
    id_dupes = 0
    for posting in raw_postings:
        if posting.id in seen_ids:
            id_dupes += 1
            continue
        seen_ids.add(posting.id)
        id_unique.append(posting)

    seen_reposts: set[tuple[str, str, str]] = set()
    unique: list[RawPosting] = []
    repost_dupes = 0
    for posting in id_unique:
        key = _repost_key(posting)
        if key in seen_reposts:
            repost_dupes += 1
            continue
        seen_reposts.add(key)
        unique.append(posting)

    return unique, id_dupes, repost_dupes


def filter_relevant_postings(
    postings: list[RawPosting],
    plan: SearchPlan,
) -> tuple[list[RawPosting], list[DroppedPostingSample]]:
    """Keep postings whose title (or title + description) matches planned title variants."""
    variants = [normalise_text(v) for v in plan.title_variants if normalise_text(v)]
    variant_tokens = [
        [t for t in v.split() if t not in _STOPWORDS and t not in _TITLE_MODIFIERS]
        for v in variants
    ]
    anchor_pool = {t for tokens in variant_tokens for t in tokens}

    kept: list[RawPosting] = []
    dropped: list[DroppedPostingSample] = []

    for posting in postings:
        title_n = normalise_text(posting.title)
        desc_n = normalise_text(posting.description)
        title_words = set(title_n.split())

        rule_a = any(v in title_n for v in variants) or any(
            tokens and all(t in title_words for t in tokens) for tokens in variant_tokens
        )
        rule_b = bool(title_words & anchor_pool) and any(v in desc_n for v in variants)

        if rule_a or rule_b:
            kept.append(posting)
        else:
            dropped.append(
                DroppedPostingSample(
                    id=posting.id,
                    title=posting.title,
                    company=posting.company,
                    reason="title/snippet did not match planned role variants",
                )
            )
    return kept, dropped


def _parse_days_old(created: str | None, now: datetime | None = None) -> int | None:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        ref = now or datetime.now(timezone.utc)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0, (ref - dt).days)
    except ValueError:
        return None


def normalise_salary(
    posting: RawPosting,
    country_code: str,
    target_currency: str | None = None,
) -> tuple[float | None, float | None, float | None, str, str, str | None]:
    """Normalise salary to annual local (or requested target) currency.

    Excludes predicted salaries and implausible values.
    Returns (min_val, max_val, mid_val, period_status, currency, fx_note).
    """
    cfg = SUPPORTED_COUNTRIES.get(country_code, SUPPORTED_COUNTRIES["us"])
    local_currency = cfg.currency

    if posting.salary_is_predicted:
        return None, None, None, "predicted", local_currency, None

    smin = posting.salary_min
    smax = posting.salary_max
    if (smin is None or smin <= 0) and (smax is None or smax <= 0):
        return None, None, None, "none", local_currency, None

    if smin is None or smin <= 0:
        smin = smax
    if smax is None or smax <= 0:
        smax = smin
    if smin > smax:
        smin, smax = smax, smin

    mid = (smin + smax) / 2.0
    hourly_cutoff = cfg.annual_min / 150.0

    if mid <= hourly_cutoff:
        ann_min = smin * cfg.hours_per_year
        ann_max = smax * cfg.hours_per_year
        period = "hourly"
    elif mid < cfg.annual_min:
        ann_min = smin * 12.0
        ann_max = smax * 12.0
        period = "monthly"
    else:
        ann_min = float(smin)
        ann_max = float(smax)
        period = "annual"

    ann_mid = (ann_min + ann_max) / 2.0
    if ann_mid < cfg.annual_min or ann_mid > cfg.annual_max:
        return None, None, None, "implausible", local_currency, None

    out_currency = local_currency
    fx_note: str | None = None
    if target_currency:
        req_curr = target_currency.strip().upper()
        if req_curr != local_currency and req_curr in FX_PER_USD and local_currency in FX_PER_USD:
            rate = FX_PER_USD[req_curr] / FX_PER_USD[local_currency]
            ann_min *= rate
            ann_max *= rate
            ann_mid *= rate
            out_currency = req_curr
            fx_note = f"Converted {local_currency} -> {req_curr} at static rate {rate:.4f} ({FX_AS_OF})."

    return round(ann_min, 2), round(ann_max, 2), round(ann_mid, 2), period, out_currency, fx_note


def clean_and_normalise_postings(
    raw_postings: list[RawPosting],
    plan: SearchPlan,
    target_currency: str | None = None,
    now: datetime | None = None,
) -> tuple[list[CleanPosting], CleaningStats, str | None]:
    """Deduplicate, filter for relevance, detect truncation, and normalise salaries."""
    unique, id_dupes, repost_dupes = dedupe_postings(raw_postings)
    relevant, dropped_samples = filter_relevant_postings(unique, plan)

    cleaned: list[CleanPosting] = []
    predicted_excluded = 0
    implausible_dropped = 0
    truncated_count = 0
    fx_note_used: str | None = None

    for p in relevant:
        if p.description.endswith("...") or p.description.endswith("…"):
            truncated_count += 1

        smin, smax, smid, status, currency, fx_note = normalise_salary(
            p, plan.country_code, target_currency
        )
        if status == "predicted":
            predicted_excluded += 1
        elif status == "implausible":
            implausible_dropped += 1
        if fx_note and fx_note_used is None:
            fx_note_used = fx_note

        cleaned.append(
            CleanPosting(
                id=p.id,
                title=p.title,
                company=p.company,
                location=p.location,
                description=p.description,
                created=p.created,
                days_old=_parse_days_old(p.created, now=now),
                annual_salary_min=smin,
                annual_salary_max=smax,
                annual_salary_mid=smid,
                salary_period_inferred=status,  # type: ignore[arg-type]
                currency=currency,
            )
        )

    c_stats = CleaningStats(
        raw_count=len(raw_postings),
        id_dupes_removed=id_dupes,
        repost_dupes_removed=repost_dupes,
        irrelevant_removed=len(dropped_samples),
        relevant_count=len(cleaned),
        predicted_salary_excluded=predicted_excluded,
        implausible_salary_dropped=implausible_dropped,
        descriptions_truncated_count=truncated_count,
        dropped_samples=dropped_samples,
    )
    return cleaned, c_stats, fx_note_used


def compute_percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (pct in 0..100) on a non-empty list."""
    if not values:
        raise ValueError("Cannot compute percentile of empty list.")
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    idx = (pct / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] + frac * (s[hi] - s[lo])


def _term_in_text(term: str, text_lower: str) -> bool:
    """Check whether a skill term appears in posting text on token boundaries."""
    escaped = re.escape(term.lower())
    # Allow C++, C#, .js, etc. while preventing 'r' or 'go' from matching inside words.
    pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    return re.search(pattern, text_lower) is not None


def normalise_and_validate_skills(raw_skills: list[str], posting_text: str) -> list[str]:
    """Map variants via SKILL_ALIASES and keep only skills verified in posting_text."""
    text_lower = posting_text.lower()
    seen: set[str] = set()
    validated: list[str] = []

    for raw in raw_skills:
        cleaned = re.sub(r"\s+", " ", raw.strip()).strip(".,;:")
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in NON_SKILL_TITLES or normalise_text(key) in NON_SKILL_TITLES:
            continue
        canonical = _ALIAS_TO_CANONICAL.get(key)
        if canonical is None:
            # Strip punctuation variants like "react.js" / "node js"
            compact = re.sub(r"[^a-z0-9+#]+", " ", key).strip()
            if compact in NON_SKILL_TITLES:
                continue
            canonical = _ALIAS_TO_CANONICAL.get(compact, cleaned)

        if canonical in seen:
            continue

        terms_to_check = [canonical.lower()]
        if canonical in SKILL_ALIASES:
            terms_to_check.extend(v.lower() for v in SKILL_ALIASES[canonical])
        elif key not in terms_to_check:
            terms_to_check.append(key)

        if any(_term_in_text(t, text_lower) for t in terms_to_check):
            seen.add(canonical)
            validated.append(canonical)

    return validated


def _cap_confidence(tag: ConfidenceTag, max_tag: ConfidenceTag) -> ConfidenceTag:
    order = {"Low": 0, "Medium": 1, "High": 2}
    return tag if order[tag] <= order[max_tag] else max_tag


def assign_confidence_tags(
    relevant_count: int,
    estimated_relevant_matches: int | None,
    recent_7d_count: int,
    recent_7d_share_pct: float,
    disclosed_pay_count: int,
    disclosed_pay_share_pct: float,
    analysed_count: int,
    top3_employer_share_pct: float,
    p25_salary: float | None,
    median_salary: float | None,
    p75_salary: float | None,
    currency: str,
    top_skills: list[SkillCount],
    descriptions_truncated: bool,
    has_failed_batches: bool,
) -> list[InsightStat]:
    """Deterministically assign High / Medium / Low confidence per market dimension."""
    # 1. Demand, recency & employer concentration
    if relevant_count < CONFIDENCE_MEDIUM_MIN:
        demand_conf: ConfidenceTag = "Low"
    elif relevant_count >= CONFIDENCE_HIGH_MIN and top3_employer_share_pct < 70.0:
        demand_conf = "High"
    else:
        demand_conf = "Medium"

    # 2. Compensation (based strictly on postings disclosing non-predicted pay)
    if disclosed_pay_count < CONFIDENCE_MEDIUM_MIN:
        pay_conf: ConfidenceTag = "Low"
    elif disclosed_pay_count >= CONFIDENCE_HIGH_MIN and p25_salary and p75_salary and (p75_salary / p25_salary) <= 2.5:
        pay_conf = "High"
    else:
        pay_conf = "Medium"

    # 3. Skills (Low when top skill < 20% share; capped at Medium whenever descriptions are truncated snippets)
    top_skill_share_pct = top_skills[0].share_pct if top_skills else 0.0
    if analysed_count < CONFIDENCE_MEDIUM_MIN or top_skill_share_pct < 20.0:
        skills_conf: ConfidenceTag = "Low"
    elif analysed_count >= CONFIDENCE_HIGH_MIN and not has_failed_batches:
        skills_conf = "High"
    else:
        skills_conf = "Medium"

    if descriptions_truncated:
        skills_conf = _cap_confidence(skills_conf, "Medium")

    est_str = f" (est. {estimated_relevant_matches} matching ads)" if estimated_relevant_matches is not None else ""
    pay_str = (
        f"; median {currency} {median_salary:,.0f}"
        if median_salary is not None and disclosed_pay_count >= MIN_DISCLOSED_PAY_FOR_DIRECTIONAL
        else "; insufficient for salary band"
    )
    if top_skills:
        skill_list = ", ".join(f"{s.skill} ({s.count}/{relevant_count})" for s in top_skills[:3])
        skill_summary = f"Most frequently cited skills: {skill_list}"
    else:
        skill_summary = f"No recurring technical skills identified across {relevant_count} postings"

    return [
        InsightStat(
            topic="Demand",
            metric_summary=(
                f"{relevant_count} active postings{est_str}, {recent_7d_count} ({recent_7d_share_pct}%) posted in last 7 days, "
                f"top 3 employers hold {top3_employer_share_pct}% of roles"
            ),
            supporting_postings=relevant_count,
            confidence=demand_conf,
        ),
        InsightStat(
            topic="Compensation",
            metric_summary=f"{disclosed_pay_count} of {relevant_count} ({disclosed_pay_share_pct}%) disclose pay{pay_str}",
            supporting_postings=disclosed_pay_count,
            confidence=pay_conf,
        ),
        InsightStat(
            topic="Skills",
            metric_summary=skill_summary,
            supporting_postings=analysed_count,
            confidence=skills_conf,
        ),
    ]


def compute_hiring_outlook(
    relevant_count: int,
    adzuna_total_count: int | None,
    raw_fetched_count: int,
    estimated_relevant_matches: int | None,
    recent_7d_share_pct: float,
    max_days_old: int,
    top3_employer_share_pct: float,
    scope_label: str,
) -> tuple[OutlookLabel, str]:
    """Compute Hiring Outlook from a 0-3 demand-side score (with thin-evidence guard)."""
    if relevant_count < OUTLOOK_MIN_RELEVANT_POSTINGS:
        return (
            "Competitive",
            f"Evidence is too thin ({relevant_count} relevant postings in {scope_label}) to score reliably; "
            "defaulted to Competitive. Adzuna reflects employer demand only, not candidate supply.",
        )

    volume_basis = estimated_relevant_matches if estimated_relevant_matches is not None else relevant_count
    even_7d_pct = min(100.0, (7.0 / max(1, max_days_old)) * 100.0)
    velocity_threshold = even_7d_pct * OUTLOOK_RECENCY_MULTIPLIER

    score = 0
    signals: list[str] = []

    if volume_basis >= OUTLOOK_HIGH_VOLUME:
        score += 1
        vol_label = (
            f"est. {volume_basis} relevant matches ({adzuna_total_count} x {relevant_count}/{raw_fetched_count})"
            if estimated_relevant_matches is not None and adzuna_total_count is not None and raw_fetched_count > 0
            else f"{volume_basis} relevant postings"
        )
        signals.append(f"high estimated volume ({vol_label})")
    if recent_7d_share_pct >= velocity_threshold:
        score += 1
        signals.append(f"elevated 7-day share ({recent_7d_share_pct:.1f}% vs {even_7d_pct:.1f}% even baseline)")
    if relevant_count >= 30 and (top3_employer_share_pct / 100.0) < OUTLOOK_HIGH_EMPLOYER_CONCENTRATION:
        score += 1
        signals.append(f"broad employer competition (top 3 hold {top3_employer_share_pct:.1f}%)")

    if score >= OUTLOOK_HARD_TO_FILL_SCORE:
        label: OutlookLabel = "Hard to fill"
    elif score >= OUTLOOK_COMPETITIVE_MIN_SCORE:
        label = "Competitive"
    else:
        label = "Favourable"

    signal_text = ", ".join(signals) if signals else "moderate/concentrated demand signals"
    reason = (
        f"Score {score}/3 for {scope_label}: {signal_text}. "
        "Note: Adzuna measures active job demand only, not candidate supply."
    )
    return label, reason


def compute_market_stats(
    clean_postings: list[CleanPosting],
    cleaning_stats: CleaningStats,
    batch_results: list[PostingSkills],
    failed_batches: list[BatchFailure],
    plan: SearchPlan,
    adzuna_total_count: int | None,
    broadened_to_country_wide: bool,
    fx_note: str | None = None,
) -> MarketStats:
    """Compute all quantitative market metrics strictly in Python."""
    relevant_count = len(clean_postings)
    country_cfg = SUPPORTED_COUNTRIES.get(plan.country_code, SUPPORTED_COUNTRIES["us"])
    scope_label = (
        f"{country_cfg.name} (country-wide)"
        if broadened_to_country_wide or not plan.location
        else plan.location
    )
    out_currency = clean_postings[0].currency if clean_postings else country_cfg.currency

    recent_7d = sum(1 for p in clean_postings if p.days_old is not None and p.days_old <= 7)
    recent_30d = sum(1 for p in clean_postings if p.days_old is not None and p.days_old <= 30)
    recent_7d_share_pct = round((recent_7d / relevant_count) * 100.0, 1) if relevant_count else 0.0
    expected_even_7d_share_pct = round(min(100.0, (7.0 / max(1, plan.max_days_old)) * 100.0), 1)

    emp_counts = Counter(p.company for p in clean_postings if p.company and p.company.lower() != "unknown")
    top_employers = [EmployerCount(company=c, count=n) for c, n in emp_counts.most_common(5)]
    top3_total = sum(e.count for e in top_employers[:3])
    top3_share_pct = round((top3_total / relevant_count) * 100.0, 1) if relevant_count else 0.0

    disclosed_mids = [p.annual_salary_mid for p in clean_postings if p.annual_salary_mid is not None]
    disclosed_count = len(disclosed_mids)
    disclosed_share_pct = round((disclosed_count / relevant_count) * 100.0, 1) if relevant_count else 0.0

    p25 = median = p75 = sal_min = sal_max = None
    if disclosed_count >= MIN_DISCLOSED_PAY_FOR_DIRECTIONAL:
        p25 = round(compute_percentile(disclosed_mids, 25.0))
        median = round(compute_percentile(disclosed_mids, 50.0))
        p75 = round(compute_percentile(disclosed_mids, 75.0))
        sal_min = round(min(disclosed_mids))
        sal_max = round(max(disclosed_mids))

    # Dedupe batch_results by posting_id in case of retries, counting each skill once per posting.
    skills_by_id: dict[str, set[str]] = {}
    for item in batch_results:
        skills_by_id[item.posting_id] = set(item.skills)

    analysed_count = len(skills_by_id) if skills_by_id else max(
        0, relevant_count - sum(fb.posting_count for fb in failed_batches)
    )
    skill_counter: Counter[str] = Counter()
    for skill_set in skills_by_id.values():
        for skill in skill_set:
            skill_counter[skill] += 1

    denom = analysed_count if analysed_count > 0 else relevant_count
    top_skills = [
        SkillCount(
            skill=sk,
            count=cnt,
            share_pct=round((cnt / denom) * 100.0, 1) if denom else 0.0,
        )
        for sk, cnt in skill_counter.most_common(15)
    ]

    estimated_relevant: int | None = None
    if adzuna_total_count is not None and cleaning_stats.raw_count > 0:
        estimated_relevant = round(adzuna_total_count * (relevant_count / cleaning_stats.raw_count))

    truncated = cleaning_stats.descriptions_truncated_count > 0
    insight_stats = assign_confidence_tags(
        relevant_count=relevant_count,
        estimated_relevant_matches=estimated_relevant,
        recent_7d_count=recent_7d,
        recent_7d_share_pct=recent_7d_share_pct,
        disclosed_pay_count=disclosed_count,
        disclosed_pay_share_pct=disclosed_share_pct,
        analysed_count=analysed_count,
        top3_employer_share_pct=top3_share_pct,
        p25_salary=p25,
        median_salary=median,
        p75_salary=p75,
        currency=out_currency,
        top_skills=top_skills,
        descriptions_truncated=truncated,
        has_failed_batches=bool(failed_batches),
    )

    outlook, outlook_reason = compute_hiring_outlook(
        relevant_count=relevant_count,
        adzuna_total_count=adzuna_total_count,
        raw_fetched_count=cleaning_stats.raw_count,
        estimated_relevant_matches=estimated_relevant,
        recent_7d_share_pct=recent_7d_share_pct,
        max_days_old=plan.max_days_old,
        top3_employer_share_pct=top3_share_pct,
        scope_label=scope_label,
    )

    return MarketStats(
        adzuna_total_count=adzuna_total_count,
        raw_fetched_count=cleaning_stats.raw_count,
        estimated_relevant_matches=estimated_relevant,
        relevant_postings=relevant_count,
        search_scope_location=scope_label,
        broadened_to_country_wide=broadened_to_country_wide or not plan.location,
        max_days_old_used=plan.max_days_old,
        recent_7d_count=recent_7d,
        recent_30d_count=recent_30d,
        recent_7d_share_pct=recent_7d_share_pct,
        expected_even_7d_share_pct=expected_even_7d_share_pct,
        top_employers=top_employers,
        top3_employer_share_pct=top3_share_pct,
        disclosed_pay_count=disclosed_count,
        disclosed_pay_share_pct=disclosed_share_pct,
        currency=out_currency,
        fx_note=fx_note,
        p25_salary=p25,
        median_salary=median,
        p75_salary=p75,
        min_salary=sal_min,
        max_salary=sal_max,
        predicted_salary_excluded=cleaning_stats.predicted_salary_excluded,
        implausible_salary_dropped=cleaning_stats.implausible_salary_dropped,
        top_skills=top_skills,
        descriptions_may_be_truncated=truncated,
        insight_stats=insight_stats,
        outlook=outlook,
        outlook_reason=outlook_reason,
    )
