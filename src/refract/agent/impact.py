"""How strongly an event is linked to the subject, and the impact ceiling — computed by code, not by the model.

LLMs tend to give one piece of news the same impact level for every reader. The ceiling fixes that: each link
between the event and the subject gets a strength, and the strongest link bounds the level the model may assign.

- strong (allows high): the event names the subject's main activity (two-digit NACE/OKVED division), a country it
  trades with, the activity of a counterparty with more than 30% of the payment flow, or a factor the subject is
  sensitive to with strength ≥ 0.8;
- moderate (at most medium): a counterparty with 10–30% of the flow, sensitivity 0.5–0.8, the subject's region,
  strong sensitivity to a secondary factor of the event;
- weak (low): only the section letter matches (section G covers both a fuel wholesaler and a clothing shop),
  weak sensitivity, a counterparty matched only by section.

In trade (divisions 45–47) the division says only “wholesale” or “retail”; the goods are in the three-digit group.
There an activity matches only the same group (46.21 grain and 46.2 in the news); news that names the division
alone is a weak link, and news about another group (grain for a building-materials wholesaler) is no division link.

Tax news that names a tax regime (the simplified system, professional income, the patent…) is a weak link for a
subject on another regime: a VAT threshold of the simplified system does not apply to the self-employed.

National factors (the policy rate, inflation, taxes, the budget, demand, credit, construction…) link the event to
the subject only when the event concerns the subject's country: a UK company's sensitivity to the policy rate is to
the Bank of England's rate, not another central bank's. Currencies, commodities, sanctions, duties and logistics
cross borders. An event whose countries are unknown is not restricted.

A product the subject holds with the institution whose price moves with the event's main factor (a loan and the
policy rate, a deposit and the policy rate) is a moderate link: the effect is direct, but its size depends on
an amount the profile does not hold. On a secondary factor of the event it is weak.

`high` additionally requires a strong event (`NewsEvent.importance` ≥ 0.6). All thresholds live in
`ImpactPolicy`, so they can be varied in sensitivity experiments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from textwrap import shorten

from ..i18n import norm_lang
from ..schemas import ImpactLevel, NewsEvent, Profile
from ..schemas.vocab import TRADE_DIVISIONS, country_code, division, factor_label, group, section_of

STRONG, MODERATE, WEAK = 3, 2, 1
CAP = {STRONG: ImpactLevel.HIGH, MODERATE: ImpactLevel.MEDIUM, WEAK: ImpactLevel.LOW}
ORDER = {ImpactLevel.LOW: 0, ImpactLevel.MEDIUM: 1, ImpactLevel.HIGH: 2}

_LEVEL = {"ru": {3: "сильная", 2: "умеренная", 1: "слабая"}, "en": {3: "strong", 2: "moderate", 1: "weak"}}
_DIRECTION = {
    "ru": {"negative": "негативно", "positive": "позитивно", "mixed": "неоднозначно", "unclear": "неясно"},
    "en": {"negative": "negative", "positive": "positive", "mixed": "mixed", "unclear": "unclear"},
}
_TEXT = {
    "exposure": {
        "ru": "{label}{note}: {reason}. Чувствительность по профилю — {direction}, сила {strength} ({factor})",
        "en": "{label}{note}: {reason}. Profile sensitivity: {direction}, strength {strength} ({factor})",
    },
    "secondary": {"ru": " (второстепенный фактор события)", "en": " (secondary factor of the event)"},
    "other_regime": {
        "ru": " (новость о режиме {event}, а субъект на {own})",
        "en": " (the news concerns {event}, the subject is on {own})",
    },
    "own_division": {
        "ru": "событие касается основного вида деятельности (NACE/ОКВЭД {code})",
        "en": "the event concerns the subject's main activity (NACE division {code})",
    },
    "own_section": {
        "ru": "совпал только раздел {section}; основной вид деятельности ({code}) событие прямо не называет",
        "en": "only section {section} matches; the event does not name the main activity ({code}) directly",
    },
    "own_trade": {
        "ru": "событие касается торговли (NACE/ОКВЭД {div}), но не называет товары; деятельность субъекта — {code}",
        "en": "the event concerns trade (division {div}) without naming the goods; the subject's activity is {code}",
    },
    "cp_trade": {
        "ru": "событие касается торговли ({div}) без указания товаров, как и деятельность {who} {cid} ({share})",
        "en": "the event concerns trade (division {div}) without naming the goods, as does the {who} {cid} ({share})",
    },
    "cp_division": {
        "ru": "событие касается отрасли {who} {cid} (код {code}, {share})",
        "en": "the event concerns the industry of {who} {cid} (division {code}, {share})",
    },
    "cp_section": {
        "ru": "совпал только раздел {section} у {who} {cid} ({share})",
        "en": "only section {section} matches for {who} {cid} ({share})",
    },
    "country": {
        "ru": "событие касается стран внешней торговли: {countries}",
        "en": "the event concerns countries the subject trades with: {countries}",
    },
    "region": {
        "ru": "событие касается региона субъекта ({region})",
        "en": "the event concerns the subject's region ({region})",
    },
    "product": {
        "ru": "у субъекта есть {product} в банке, их стоимость зависит от фактора «{label}»{note}",
        "en": "the subject holds {product} with the institution, priced off “{label}”{note}",
    },
    "customer": {"ru": "покупателя", "en": "customer"},
    "supplier": {"ru": "поставщика", "en": "supplier"},
    "in": {"ru": "{share:.0%} входящих платежей", "en": "{share:.0%} of incoming payments"},
    "out": {"ru": "{share:.0%} исходящих платежей", "en": "{share:.0%} of outgoing payments"},
    "no_exposures": {
        "ru": "чувствительности не рассчитаны — без данных не выше medium",
        "en": "sensitivities are not computed — without data at most medium",
    },
    "none": {"ru": "прямых связей нет — общий макрофон", "en": "no direct links — general macro background"},
    "link": {"ru": "{level} связь: {text}", "en": "{level} link: {text}"},
    "weak_event": {
        "ru": "{reason}, но само событие слабое (сила {importance})",
        "en": "{reason}, but the event itself is weak (strength {importance})",
    },
}


# Products whose price or yield moves with a factor. Only factors that price the product whatever its details:
# an FX account or an investment portfolio is linked to a currency or a market only through its composition,
# which the profile does not hold — that link comes from the subject's sensitivities (`Exposure`), not from here.
PRODUCT_FACTORS: dict[str, tuple[str, ...]] = {
    "policy_rate": ("loans", "mortgage", "leasing", "factoring", "deposits"),
    "credit_market": ("loans", "mortgage", "leasing"),
}
_PRODUCT = {
    "ru": {
        "loans": "кредиты",
        "mortgage": "ипотека",
        "leasing": "лизинг",
        "factoring": "факторинг",
        "deposits": "депозиты",
    },
    "en": {
        "loans": "loans",
        "mortgage": "a mortgage",
        "leasing": "leasing",
        "factoring": "factoring",
        "deposits": "deposits",
    },
}


# Tax regimes named in a news item and in a profile's free-text `tax_regime`. A tax news item about one regime
# (the VAT threshold of the simplified system) is background for a subject on another one (professional income).
TAX_REGIMES: dict[str, tuple[str, dict[str, str]]] = {
    "usn": (
        r"упрощ[её]н\w*|упрощёнк\w*|упрощенк\w*|\bУСН\b|simplified tax",
        {"ru": "УСН", "en": "the simplified tax system"},
    ),
    "npd": (
        r"\bНПД\b|самозанят\w*|налог\w* на профессиональн\w* доход|professional income tax|self-employ\w*",
        {"ru": "НПД", "en": "the professional income tax"},
    ),
    "osno": (
        r"\bОСНО?\b|общ(?:ая|ей|ую) систем\w* налогообложения|general tax(?:ation)? (?:system|regime)",
        {"ru": "ОСНО", "en": "the general tax system"},
    ),
    "psn": (r"\bПСН\b|патентн\w* систем\w*|patent tax", {"ru": "ПСН", "en": "the patent tax system"}),
    "eshn": (
        r"\bЕСХН\b|сельскохозяйственн\w* налог|unified agricultural tax",
        {"ru": "ЕСХН", "en": "the agricultural tax"},
    ),
}


def tax_regimes(text: str | None) -> set[str]:
    """The tax regimes a text names."""
    if not text:
        return set()
    return {k for k, (rx, _) in TAX_REGIMES.items() if re.search(rx, text, re.IGNORECASE)}


def _regime_names(keys: set[str], lang: str) -> str:
    return ", ".join(TAX_REGIMES[k][1][norm_lang(lang)] for k in sorted(keys))


def _num(x: float, lang: str) -> str:
    text = f"{x:.1f}"
    return text.replace(".", ",") if norm_lang(lang) == "ru" else text


def _t(key: str, lang: str, **kw: object) -> str:
    return _TEXT[key][norm_lang(lang)].format(**kw)


@dataclass(frozen=True)
class ImpactPolicy:
    """Thresholds of the impact ceiling."""

    high_importance: float = 0.6  # high only for events that are strong by themselves
    low_importance: float = 0.3  # a very weak event never rises above low
    share_min: float = 0.1  # counterparties below 10% of the flow are not a link
    share_high: float = 0.3  # above 30% — a strong link
    strong_exposure: float = 0.8
    moderate_exposure: float = 0.5


DEFAULT_IMPACT = ImpactPolicy()


@dataclass(frozen=True)
class Link:
    """One link between the event and the subject: what matched and how strong the link is."""

    kind: str  # exposure | product | own_division | own_section | counterparty | country | region
    text: str
    level: int
    feature: str = ""  # the subject's feature key the link rests on

    def render(self, lang: str = "ru") -> str:
        noun = "связь" if norm_lang(lang) == "ru" else "link"
        return f"{_LEVEL[norm_lang(lang)][self.level]} {noun} — {self.text}"


@dataclass(frozen=True)
class ImpactCap:
    level: ImpactLevel
    reason: str


def event_groups(e: NewsEvent) -> set[str]:
    """Three-digit groups the event names (for trade, where the division does not say what is traded)."""
    codes = [*e.industry_codes, *(f[7:] for f in e.macro_factors if f.startswith("sector:"))]
    return {g for g in map(group, codes) if g}


def activity_match(code: str | None, divisions: set[str], groups: set[str]) -> int:
    """How an activity code matches the event: STRONG — the same activity; WEAK — trade named only as a division;
    0 — no match (another division, or another group of the same trade division)."""
    d = division(code)
    if not d or d not in divisions:
        return 0
    if d not in TRADE_DIVISIONS:
        return STRONG
    named = {g for g in groups if g.startswith(f"{d}.")}
    if not named:
        return WEAK
    return STRONG if group(code) in named else 0


def event_divisions(e: NewsEvent) -> set[str]:
    """Divisions the event concerns: its industry codes and sector:<code> factors."""
    out = {d for d in map(division, e.industry_codes) if d}
    out |= {d for f in e.macro_factors if f.startswith("sector:") and (d := division(f[7:]))}
    return out


def thesis_fits(thesis, e: NewsEvent) -> bool | None:
    """Is the institution's thesis about what the event is about? By its macro factors (a sector alone is too broad:
    a VAT threshold thesis tagged “catering” is not about coffee shops closing for lack of demand); by sector only
    for a thesis that has no other factor. None — cannot tell: the event or the thesis is untagged."""
    if not e.macro_factors or not thesis.factors:
        return None
    factors = {canonical_factor(f) for f in e.macro_factors}
    divisions = event_divisions(e)
    own = [f for f in thesis.factors if not f.startswith("sector:")] or list(thesis.factors)
    return any(_factor_hit(f, factors, divisions) for f in own)


def canonical_factor(factor: str) -> str:
    """Normalise country and FX codes and ignore case in free-text commodity and region names."""
    if factor.startswith("country:"):
        return f"country:{country_code(factor[8:])}"
    if factor.startswith("fx:"):
        return f"fx:{factor[3:].strip().upper()}"
    if factor.startswith(("commodity:", "region:")):
        prefix, name = factor.split(":", 1)
        return f"{prefix}:{' '.join(name.casefold().split())}"
    return factor


# Factors that describe one country's economy; the rest (fx:, commodities, sanctions, tariffs, logistics) cross borders.
NATIONAL_FACTORS = frozenset(
    {
        "policy_rate", "inflation", "taxes", "budget", "sme_support", "labor_market", "consumer_demand",
        "credit_market", "construction", "regulation", "gdp", "bonds", "equities", "energy_prices",
    }
)  # fmt: skip


def abroad(p: Profile, e: NewsEvent) -> bool:
    """The event concerns other countries than the subject's (False when either is unknown)."""
    countries, home = event_countries(e), country_code(p.country or "")
    return bool(countries) and bool(home) and home not in countries


def event_countries(e: NewsEvent) -> set[str]:
    names = list(e.countries) + [f[8:] for f in e.macro_factors if f.startswith("country:")]
    return {c for c in map(country_code, names) if c}


def _exposure_level(strength: float, policy: ImpactPolicy) -> int:
    if strength >= policy.strong_exposure:
        return STRONG
    if strength >= policy.moderate_exposure:
        return MODERATE
    return WEAK


def _factor_hit(factor: str, factors: set[str], divisions: set[str]) -> bool:
    if canonical_factor(factor) in factors:
        return True
    return factor.startswith("sector:") and division(factor[7:]) in divisions


def event_links(
    p: Profile, e: NewsEvent, lang: str = "ru", policy: ImpactPolicy = DEFAULT_IMPACT
) -> list[Link]:
    """How the event touches the subject: matching factors, activities, countries, counterparties, region."""
    links: list[Link] = []
    factors = {canonical_factor(f) for f in e.macro_factors}
    divisions = event_divisions(e)
    sections = set(e.industry_sections) | {s for s in map(section_of, divisions) if s}

    # The first factor of an event is the main one (the classifier puts it first). A policy-rate decision may
    # mention the labour market, but for a subject with a payroll that is background, not a strong link.
    primary = canonical_factor(e.macro_factors[0]) if e.macro_factors else None
    foreign = abroad(p, e)
    news_regimes = tax_regimes(" ".join([e.title, e.summary, *(f.text for f in e.key_facts)]))
    own_regimes = tax_regimes(p.tax_regime)
    other_regime = bool(news_regimes and own_regimes and not news_regimes & own_regimes)
    for x in sorted(p.exposures, key=lambda x: -x.strength):
        if not _factor_hit(x.factor, factors, divisions):
            continue
        if foreign and (canonical_factor(x.factor) in NATIONAL_FACTORS or x.factor.startswith("region:")):
            continue  # another country's rate, taxes or demand
        level, note = _exposure_level(x.strength, policy), ""
        if x.via == "group":
            level = max(WEAK, level - 1)
        if len(e.macro_factors) > 1 and canonical_factor(x.factor) != primary:
            level, note = max(WEAK, level - 1), _t("secondary", lang)
        if other_regime and canonical_factor(x.factor) == "taxes":
            own, news = _regime_names(own_regimes, lang), _regime_names(news_regimes, lang)
            level, note = WEAK, _t("other_regime", lang, event=news, own=own)
        text = _t(
            "exposure",
            lang,
            factor=x.factor,
            label=factor_label(canonical_factor(x.factor), lang),
            note=note,
            direction=_DIRECTION[norm_lang(lang)][x.direction.value],
            strength=_num(x.strength, lang),
            reason=x.reason.rstrip(".; "),
        )
        links.append(Link("exposure", text, level, x.factor))

    # Products priced off a factor of the event; a factor already covered by a sensitivity is not counted twice.
    covered = {canonical_factor(x.factor) for x in p.exposures}
    held = {k for k, v in p.products.model_dump().items() if v}
    for factor in [primary, *sorted(factors - {primary})] if primary else []:
        if factor in covered or (foreign and factor in NATIONAL_FACTORS):
            continue
        for product in PRODUCT_FACTORS.get(factor, ()):
            if product not in held:
                continue
            held.discard(product)  # one link per product, on the strongest factor
            main = factor == primary
            note = "" if main else _t("secondary", lang)
            name = _PRODUCT[norm_lang(lang)][product]
            text = _t("product", lang, product=name, label=factor_label(factor, lang), note=note)
            links.append(Link("product", text, MODERATE if main else WEAK, f"products.{product}"))

    groups = event_groups(e)
    if p.industry:
        own_div, own_sec = division(p.industry.code), p.industry.section or section_of(p.industry.code)
        match = activity_match(p.industry.code, divisions, groups)
        if match == STRONG:
            links.append(Link("own_division", _t("own_division", lang, code=own_div), STRONG, "industry"))
        elif match == WEAK:
            text = _t("own_trade", lang, div=own_div, code=p.industry.code)
            links.append(Link("own_section", text, WEAK, "industry"))
        elif own_sec and own_sec in sections:
            links.append(
                Link(
                    "own_section",
                    _t("own_section", lang, section=own_sec, code=p.industry.code),
                    WEAK,
                    "industry",
                )
            )

    for cp in p.counterparties:
        if not cp.industry or cp.share_of_flow < policy.share_min:
            continue
        who = _t("customer" if cp.role == "customer" else "supplier", lang)
        share = _t("in" if cp.role == "customer" else "out", lang, share=cp.share_of_flow)
        cp_div = division(cp.industry.code)
        cp_sec = cp.industry.section or section_of(cp.industry.code)
        strong = cp.share_of_flow > policy.share_high
        match = activity_match(cp.industry.code, divisions, groups)
        if match == WEAK:  # trade named without the goods: no more than a section match
            text = _t("cp_trade", lang, div=cp_div, who=who, cid=cp.counterparty_id, share=share)
            links.append(Link("counterparty", text, WEAK, f"counterparties.{cp.role}.{cp.counterparty_id}"))
        elif match == STRONG:
            text = _t("cp_division", lang, who=who, cid=cp.counterparty_id, code=cp_div, share=share)
            links.append(
                Link(
                    "counterparty",
                    text,
                    STRONG if strong else MODERATE,
                    f"counterparties.{cp.role}.{cp.counterparty_id}",
                )
            )
        elif cp_sec and cp_sec in sections:  # a section letter spans whole sectors: weak whatever the share
            text = _t("cp_section", lang, section=cp_sec, who=who, cid=cp.counterparty_id, share=share)
            links.append(Link("counterparty", text, WEAK, f"counterparties.{cp.role}.{cp.counterparty_id}"))

    countries = event_countries(e)
    trade = [c for c in p.foreign_trade.countries if country_code(c) in countries]
    if trade:
        links.append(
            Link("country", _t("country", lang, countries=", ".join(trade)), STRONG, "foreign_trade")
        )

    regions = [" ".join(r.casefold().split()) for r in e.regions] + [
        f[7:] for f in factors if f.startswith("region:")
    ]
    region = " ".join((p.region or "").casefold().split())
    if not foreign and region and any(region in r or r in region for r in regions if r):
        links.append(Link("region", _t("region", lang, region=p.region), MODERATE, "region"))
    return links


def impact_cap(
    p: Profile,
    e: NewsEvent,
    links: list[Link] | None = None,
    lang: str = "ru",
    policy: ImpactPolicy = DEFAULT_IMPACT,
) -> ImpactCap:
    """The highest impact level allowed for this subject × event pair."""
    links = event_links(p, e, lang, policy) if links is None else links
    best = max((x.level for x in links), default=0)
    if not p.exposures and best < STRONG:
        return ImpactCap(ImpactLevel.MEDIUM, _t("no_exposures", lang))
    if best == 0:
        return ImpactCap(ImpactLevel.LOW, _t("none", lang))
    level = CAP[best]
    top = next(x for x in links if x.level == best)
    summary = shorten(top.text, width=140, placeholder="…") if len(top.text) > 140 else top.text
    reason = _t("link", lang, level=_LEVEL[norm_lang(lang)][best], text=summary)
    if level == ImpactLevel.HIGH and e.importance < policy.high_importance:
        level, reason = (
            ImpactLevel.MEDIUM,
            _t("weak_event", lang, reason=reason, importance=_num(e.importance, lang)),
        )
    elif level == ImpactLevel.MEDIUM and e.importance < policy.low_importance:
        level, reason = (
            ImpactLevel.LOW,
            _t("weak_event", lang, reason=reason, importance=_num(e.importance, lang)),
        )
    return ImpactCap(level, reason)


def above(level: ImpactLevel | str, cap: ImpactLevel) -> bool:
    return ORDER[ImpactLevel(level)] > ORDER[cap]
