"""A local news file and a posted article may differ in whether the timestamp carries an offset."""

from datetime import datetime, timedelta, timezone

from refract.facade import news_from_text
from refract.schemas import NewsEvent


def test_publication_without_offset_uses_utc(store) -> None:
    event = news_from_text("New item", "A synthetic item.", published_at=datetime(2026, 10, 30, 10))
    assert event.published_at == datetime(2026, 10, 30, 10, tzinfo=timezone.utc)
    assert event.articles[0].published_at == event.published_at
    data = event.model_dump(mode="json")
    data["published_at"] = "2026-10-30T14:00:00+05:00"
    data["articles"][0]["published_at"] = "2026-10-30T09:00:00"
    other = NewsEvent.model_validate(data)
    assert other.published_at.utcoffset() == timedelta(hours=5)
    assert other.published_at == other.articles[0].published_at < event.published_at
    ordered = sorted([event, other, *store.events.values()], key=lambda e: e.published_at)
    assert ordered.index(other) < ordered.index(event)
