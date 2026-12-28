"""Detect a narrow class of unsupported premises at the start of an assertion."""

from __future__ import annotations

import re

from ...schemas import InsightContent, IssueCode, Origin, VerificationIssue
from ..context import InsightContext
from .messages import finding

# A conditional consequence ("may affect ...") does not make its premise uncertain.
# Match only a declarative opening. Leave questions, explicit conditions and hypotheses to the reviewer.
_COUNT = re.compile(
    r"^(?:(?:рост|увеличение|снижение|сокращение|падение) (?:числа|количества|объ[её]ма|\d+)"
    r"|(?:the |an? )?(?:increase|decrease|rise|fall|decline|growth|drop) in (?:the )?(?:number|volume|count))\b",
    re.I,
)
_COMPARISON = re.compile(
    r"\b(?:рост\w*|вырос\w*|увелич\w*|сни[жз]\w*|сокра[тщ]\w*|упал\w*|падени\w*|больше|меньше|"
    r"выше|ниже|превыс\w*|сравнен\w*|относительно|г/г|к/к|"
    r"grow\w*|grew|increas\w*|decreas\w*|rise\w*|rising|rose|fall\w*|fell|declin\w*|drop\w*|"
    r"higher|lower|more|fewer|less|up|down|compared|versus|yoy|qoq)\b|[+−-]\d+(?:[.,]\d+)?\s*%",
    re.I,
)
_ROUTE = re.compile(
    r"^(?:перенаправление|(?:изменение|смена) (?:маршрута|логистики)|"
    r"(?:the |a )?(?:rerouting|re-routing|redirection|diversion) of)\b",
    re.I,
)
_ROUTE_CHANGE = re.compile(
    r"\b(?:перенаправ\w*|переориент\w*|измен\w*|смен\w*|вместо|ранее|теперь|нов\w* маршрут\w*|"
    r"re-?rout\w*|redirect\w*|divert\w*|diversion|shift\w*|switch\w*|previously|instead|new route|chang\w*)\b",
    re.I,
)


_UNCERTAIN = re.compile(
    r"\b(?:не (?:подтверж\w*|доказ\w*|установ\w*|следует|указан\w*|зафикс\w*)|под вопросом|"
    r"пока неизвест\w*|неизвест\w*|неяс\w*|подтвердить нельзя|нельзя (?:подтвердить|установить)|"
    r"unconfirmed|unknown|unclear|unverified|unsupported|uncertain|(?:not|cannot be) (?:shown|reported|"
    r"confirmed|established|inferred|supported|verified))\b",
    re.I,
)


_APPROXIMATE = re.compile(
    r"\b(?:почти|около|примерно|порядка|более|менее|almost|nearly|about|around|approximately|"
    r"more than|less than|over|under)\s+(\d+(?:[.,]\d+)?)\b",
    re.I,
)


def loses_qualifier(headline: str, evidence: str) -> bool:
    """Reject a rewritten headline that turns an approximate figure into an exact one."""
    for match in _APPROXIMATE.finditer(evidence):
        number = match.group(1)
        if re.search(rf"(?<![\d.,]){re.escape(number)}(?!\d)", headline) and not any(
            m.group(1) == number for m in _APPROXIMATE.finditer(headline)
        ):
            return True
    return False


def unsupported_change(text: str, evidence: str) -> bool:
    text = " ".join(text.split())
    if text.endswith("?") or _UNCERTAIN.search(text):
        return False
    return bool(
        (_COUNT.match(text) and not _COMPARISON.search(evidence))
        or (_ROUTE.match(text) and not _ROUTE_CHANGE.search(evidence))
    )


def comparison_issues(content: InsightContent, ctx: InsightContext) -> list[VerificationIssue]:
    """Look for evidence of change in the cited articles, in either supported language."""
    sources = {
        f"src_{article.article_id}": f"{article.title} {article.text or event.summary}"
        for event in [ctx.event, *ctx.related]
        for article in event.articles
    }
    issues = []
    for claim in content.all_claims():
        if claim.origin is Origin.HYPOTHESIS:
            continue
        # A profile explains sensitivity. Citing it alongside an article cannot
        # establish a market trend. Leave research-based claims to the reviewer.
        ids = [sid for sid in claim.source_ids if sid != "src_profile"]
        if not ids or any(sid not in sources for sid in ids):
            continue
        if unsupported_change(claim.text, " ".join(sources[sid] for sid in ids)):
            issues.append(
                VerificationIssue(
                    code=IssueCode.CONTRADICTION,
                    severity="error",
                    claim_id=claim.claim_id,
                    message=finding("change", ctx.lang, cid=claim.claim_id),
                    fix_hint=finding("change_hint", ctx.lang),
                )
            )
    return issues
