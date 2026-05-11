from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
import re
from urllib.error import HTTPError, URLError
from urllib.parse import quote_plus
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET


TRUSTED_SOURCE_FRAGMENTS = {
    "reuters",
    "associated press",
    "ap news",
    "bbc",
    "the hindu",
    "indian express",
    "hindustan times",
    "ndtv",
    "espncricinfo",
    "cricbuzz",
    "bcci",
    "icc",
    "sky sports",
    "pti",
    "press trust of india",
    "ani",
    "times of india",
    "economic times",
    "livemint",
    "the guardian",
    "al jazeera",
    "npr",
    "cnn",
    "abc news",
    "cbs news",
    "nbc news",
}

SPORTS_SOURCE_FRAGMENTS = {
    "espncricinfo",
    "cricbuzz",
    "bcci",
    "icc",
    "sky sports",
    "ndtv",
    "the hindu",
    "indian express",
    "times of india",
}

STOP_WORDS = {
    "about",
    "after",
    "against",
    "also",
    "an",
    "and",
    "are",
    "ask",
    "asked",
    "been",
    "being",
    "can",
    "claim",
    "completed",
    "did",
    "does",
    "for",
    "from",
    "happen",
    "happend",
    "happened",
    "has",
    "have",
    "if",
    "in",
    "is",
    "it",
    "like",
    "news",
    "of",
    "on",
    "or",
    "real",
    "so",
    "that",
    "the",
    "this",
    "to",
    "user",
    "was",
    "which",
    "with",
}


class LiveNewsVerifier:
    def __init__(self, enabled=True, days=3, timeout=5, max_results=10):
        self.enabled = enabled
        self.days = days
        self.timeout = timeout
        self.max_results = max_results

    def verify(self, text, title=""):
        if not self.enabled:
            return self._empty("DISABLED", "Live verification is disabled.")

        query = self._build_query(title, text)
        if len(query) < 4:
            return self._empty("NO_QUERY", "Not enough claim text for live verification.")

        items, error = self._search_google_news(query)
        if error:
            result = self._empty("UNAVAILABLE", "Live news search is currently unavailable.")
            result["query"] = query
            result["error"] = error
            return result
        if not items:
            result = self._empty("NO_MATCH", "No recent trusted-news match was found.")
            result["query"] = query
            return result

        claim_tokens = self._tokens(f"{title} {text}")
        query_tokens = self._tokens(query)
        ranked = []
        for item in items:
            evidence_text = f"{item['title']} {item['summary']} {item['source']}"
            evidence_tokens = self._tokens(evidence_text)
            trusted = self._is_trusted(item["source"], item["title"])
            score = self._score_match(claim_tokens, query_tokens, evidence_tokens, item, trusted)
            ranked.append(
                {
                    **self._public_item(item),
                    "trusted": trusted,
                    "score": round(score * 100, 2),
                }
            )

        ranked.sort(key=lambda item: item["score"], reverse=True)
        best = ranked[0]["score"] / 100
        has_trusted = any(item["trusted"] and item["score"] >= 34 for item in ranked[:5])

        if best >= 0.52 and has_trusted:
            status = "VERIFIED"
            message = "Recent trusted reports match this claim."
        elif best >= 0.34:
            status = "PARTIAL_MATCH"
            message = "Recent reports are related, but the claim needs careful reading."
        else:
            status = "NO_MATCH"
            message = "No strong recent trusted-news match was found."

        return {
            "status": status,
            "score": round(best * 100, 2),
            "query": query,
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "message": message,
            "matches": ranked[:4],
        }

    def _search_google_news(self, query):
        search_query = quote_plus(f"{query} when:{self.days}d")
        url = f"https://news.google.com/rss/search?q={search_query}&hl=en-IN&gl=IN&ceid=IN:en"
        request = Request(url, headers={"User-Agent": "SentinelAI/1.0"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = response.read()
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            return [], str(exc)

        try:
            root = ET.fromstring(payload)
        except ET.ParseError as exc:
            return [], f"Could not parse news feed: {exc}"

        items = []
        for node in root.findall(".//item")[: self.max_results]:
            source_node = node.find("source")
            items.append(
                {
                    "title": self._clean(node.findtext("title", "")),
                    "summary": self._clean(node.findtext("description", "")),
                    "source": self._clean(source_node.text if source_node is not None else ""),
                    "url": self._clean(node.findtext("link", "")),
                    "published_at": self._format_date(node.findtext("pubDate", "")),
                    "_published_dt": self._parse_date(node.findtext("pubDate", "")),
                }
            )
        return items, None

    def _score_match(self, claim_tokens, query_tokens, evidence_tokens, item, trusted):
        if not evidence_tokens:
            return 0.0
        claim_overlap = len(claim_tokens & evidence_tokens) / max(len(claim_tokens), 1)
        query_overlap = len(query_tokens & evidence_tokens) / max(len(query_tokens), 1)
        recency = self._recency_score(item.get("_published_dt"))
        trust = 1.0 if trusted else 0.35
        score = max(claim_overlap, query_overlap * 0.92) * 0.66 + recency * 0.1 + trust * 0.18

        sports_query = {"ipl", "cricket", "bcci", "match", "matches", "score", "won", "beat"} & (
            claim_tokens | query_tokens
        )
        sports_source = self._has_fragment(item["source"], SPORTS_SOURCE_FRAGMENTS)
        if sports_query and sports_source and query_overlap >= 0.18:
            score += 0.18
        return min(score, 1.0)

    def _build_query(self, title, text):
        candidate = f"{title.strip()} {self._first_sentence(text)}".strip()
        if len(candidate) < 16:
            candidate = f"{title} {text}".strip()
        tokens = []
        for token in re.findall(r"[A-Za-z0-9]+", candidate):
            lowered = token.lower()
            if lowered not in STOP_WORDS and len(lowered) > 2:
                tokens.append(token)
            if len(tokens) >= 14:
                break
        return " ".join(tokens)

    def _first_sentence(self, text):
        text = re.sub(r"\s+", " ", text.strip())
        parts = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)
        return parts[0] if parts else text[:180]

    def _tokens(self, text):
        return {
            token
            for token in re.findall(r"[a-z0-9]+", text.lower())
            if len(token) > 2 and token not in STOP_WORDS
        }

    def _is_trusted(self, source, title):
        return self._has_fragment(source, TRUSTED_SOURCE_FRAGMENTS) or self._has_fragment(
            title, TRUSTED_SOURCE_FRAGMENTS
        )

    def _has_fragment(self, value, fragments):
        lowered = value.lower()
        return any(fragment in lowered for fragment in fragments)

    def _recency_score(self, value):
        if not value:
            return 0.4
        age_seconds = max((datetime.now(timezone.utc) - value).total_seconds(), 0)
        age_days = age_seconds / 86400
        return max(0.15, 1 - (age_days / max(self.days, 1)))

    def _parse_date(self, value):
        try:
            parsed = parsedate_to_datetime(value)
            return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            return None

    def _format_date(self, value):
        parsed = self._parse_date(value)
        return parsed.isoformat() if parsed else ""

    def _public_item(self, item):
        return {key: value for key, value in item.items() if not key.startswith("_")}

    def _clean(self, value):
        value = re.sub(r"<[^>]+>", " ", value or "")
        return re.sub(r"\s+", " ", unescape(value)).strip()

    def _empty(self, status, message):
        return {
            "status": status,
            "score": 0.0,
            "query": "",
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "message": message,
            "matches": [],
        }
