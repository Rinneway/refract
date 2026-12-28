"""Synthetic comparisons and supply routes, separate from evaluation data."""

import pytest

from refract.agent.checks.comparisons import comparison_issues, loses_qualifier, unsupported_change
from refract.agent.context import InsightContext
from refract.demo import _rate_draft
from refract.schemas import InsightContent, Origin


@pytest.mark.parametrize(
    ("claim", "level", "change"),
    [
        ("Рост числа заявок может увеличить нагрузку.", "Подано 30 заявок.", "Число заявок выросло."),
        ("Снижение объёма перевозок", "За квартал перевезли 20 т.", "Объём снизился на 5%."),
        ("An increase in the number of trips", "Trips carry risk.", "Trip counts rose."),
        ("A drop in volume", "Volume was 300 kg.", "Volume fell by 10%."),
        ("Смена маршрута повлияет на сроки.", "Поезд идёт на север.", "Маршрут изменён."),
        ("Rerouting of freight may affect costs.", "Freight goes east.", "Freight was diverted."),
    ],
)
def test_level_alone_does_not_establish_a_change(claim, level, change):
    assert unsupported_change(claim, level)
    assert not unsupported_change(claim, change)


@pytest.mark.parametrize(
    "text",
    [
        "Если число заявок вырастет, проверьте график.",
        "Рост числа заявок не подтверждён.",
        "Рост числа заявок?",
        "The increase in the number of orders is unconfirmed.",
        "If orders rise, check spare capacity.",
        "Possible rerouting of freight.",
    ],
)
def test_no_finding_for_conditions_or_missing_evidence(text):
    assert not unsupported_change(text, "Only one observation.")


def test_rewritten_headline_preserves_qualified_numbers():
    assert loses_qualifier("Отгружено 120 т", "За год отгружено почти 120 т.")
    assert loses_qualifier("120 units delivered", "Nearly 120 units delivered.")
    assert not loses_qualifier("Almost 120 units delivered", "Nearly 120 units delivered.")
    assert not loses_qualifier("1200 units delivered", "About 120 customers bought 1200 units.")


def test_another_article_cannot_supply_a_missing_comparison(store):
    event = store.events["ev_rate_hold_ru"].model_copy(deep=True)
    article = event.articles[0].model_copy(update={"title": "Orders", "text": "Orders total 50."})
    other = article.model_copy(update={"article_id": "other", "text": "Sales increased."})
    event.articles = [article, other]
    ctx = InsightContext(profile=store.profiles["demo_grain_farm"], event=event, lang="en")
    draft = InsightContent.model_validate(_rate_draft(False))
    claim = draft.why_it_matters[0]
    claim.origin = Origin.AI
    claim.text = "The increase in the number of orders may affect capacity."
    claim.source_ids = [f"src_{article.article_id}"]
    issues = comparison_issues(draft, ctx)
    assert [(issue.claim_id, issue.severity) for issue in issues] == [(claim.claim_id, "error")]
    claim.source_ids.append("src_profile")
    assert comparison_issues(draft, ctx) == issues
    claim.origin = Origin.HYPOTHESIS
    assert not comparison_issues(draft, ctx)
