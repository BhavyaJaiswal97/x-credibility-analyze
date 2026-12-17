"""Evidence retrieval for claim credibility analysis."""

import concurrent.futures
import email.utils
import html
import ipaddress
import logging
import os
import re
import socket
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html.parser import HTMLParser

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    import trafilatura
except Exception:
    trafilatura = None

try:
    from googlenewsdecoder import gnewsdecoder
except Exception:
    gnewsdecoder = None

try:
    from ddgs import DDGS
except Exception:
    DDGS = None

log = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0"
MAX_PAGE_BYTES = 2_000_000
MAX_REDIRECTS = 5
RETRIEVAL_DEADLINE = 8          # seconds, all search providers together
PASSAGE_DEADLINE = 6            # seconds, all page fetches together
FACT_CHECK_MATCH_THRESHOLD = 0.70  # tune on your own labelled examples
MAX_PER_DOMAIN = 2               # keeps one publisher from filling every slot

# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

FACT_CHECK_DOMAINS = [
    "snopes.com", "factcheck.org", "politifact.com", "altnews.in", "boomlive.in",
    "factly.in", "vishvasnews.com", "newschecker.in", "factcheck.afp.com",
    "fullfact.org", "leadstories.com", "checkyourfact.com",
]

# No ".eu": anyone can register one. europa.eu is listed explicitly instead.
PRIMARY_DOMAIN_SUFFIXES = (".gov", ".gov.in", ".nic.in", ".gov.uk", ".mil", ".edu", ".int")
PRIMARY_DOMAINS = [
    "pib.gov.in", "mea.gov.in", "rbi.org.in", "who.int", "un.org", "nasa.gov",
    "europa.eu", "sec.gov", "cdc.gov",
]

MAJOR_DOMAINS = [
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "theguardian.com",
    "nytimes.com", "washingtonpost.com", "npr.org", "aljazeera.com",
    "bloomberg.com", "cnbc.com", "thehindu.com", "indianexpress.com",
    "newindianexpress.com", "economictimes.indiatimes.com", "livemint.com",
    "ndtv.com", "afp.com", "dw.com", "france24.com",
]

# Outlets whose /fact-check sections count as fact-checkers.
FACT_CHECK_SECTION_DOMAINS = MAJOR_DOMAINS + ["indiatoday.in", "thequint.com"]

# Matched against the whole source name, never as substrings.
MAJOR_SOURCE_NAMES = {
    "reuters", "associated press", "ap news", "bbc", "bbc news", "guardian",
    "new york times", "washington post", "npr", "al jazeera",
    "al jazeera english", "bloomberg", "cnbc", "hindu", "indian express",
    "new indian express", "economic times", "livemint", "mint", "ndtv", "afp",
    "deutsche welle", "dw", "france 24", "pti", "ani",
}

FACT_CHECK_NAMES = {
    "snopes", "snopes.com", "factcheck.org", "politifact", "alt news", "boom",
    "boomlive", "factly", "vishvas news", "newschecker", "afp fact check",
    "reuters fact check", "pib fact check", "full fact", "lead stories",
}

# ---------------------------------------------------------------------------
# Text patterns
# ---------------------------------------------------------------------------

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "and", "or", "but", "if", "that", "this", "it", "its", "they", "their",
    "breaking", "news", "update", "just", "confirm", "confirms", "says",
    "said", "report", "reports", "viral", "watch", "video", "claim", "claims",
    "about", "after", "before", "over", "into", "more", "than", "have", "has",
    "had", "will", "would", "could", "should", "also", "very", "here", "today",
    "new", "status", "twitter", "tweet", "post", "thread", "share", "shared",
    "latest", "live", "read", "full", "interview",
}

ASSERTIVE_VERBS = re.compile(
    r"\b(is|are|was|were|has|have|had|will|would|says|said|confirmed|confirms|"
    r"concluded|concludes|signed|signs|announced|announces|denied|denies|"
    r"claimed|claims|rejected|rejects|banned|bans|launched|launches|approved|"
    r"approves|killed|kills|arrested|died|dies|won|wins|lost|loses|cut|cuts|"
    r"raised|raises|hit|hits|fell|falls|rose|rises|passed|passes|blocked|"
    r"blocks|warned|warns|filed|files|sued|sues|found|finds|shows|showed|"
    r"reported|reports|wrapped|wraps|agreed|agrees|halted|halts|ordered|orders)\b",
    re.I,
)

X_URL_RE = re.compile(
    r"^https?://(?:www\.|mobile\.)?(?:x|twitter)\.com/([^/]+)/status/(\d+)", re.I
)
ENTITY_STOP = {
    "The", "This", "That", "These", "Those", "Breaking", "Watch", "Video",
    "From", "Just", "Live", "Update", "News", "Report", "Today",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
}
NUM_TOKEN_RE = re.compile(
    r"\b(\d+(?:,\d+)*(?:\.\d+)?)"
    r"(?:\s*(%|(?:percent|per cent|billion|million|trillion|crore|lakh|"
    r"days?|weeks?|months?|years?)\b))?",
    re.I,
)
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
NEGATION_RE = re.compile(r"\b(?:not|no|never|none|denies|denied)\b|n['’]t\b", re.I)

NEGATED_TRUE_RE = re.compile(
    r"\b(?:not|isn['’]?t|never|no longer)\s+(?:(?:entirely|quite|strictly|completely)\s+)?"
    r"(?:true|accurate|correct|verified|authentic|confirmed)\b",
    re.I,
)
NEGATED_FALSE_RE = re.compile(r"\bnot\s+(?:false|fake|a hoax|altered|doctored)\b", re.I)
REFUTE_RATING_RE = re.compile(
    r"\b(false|fake|hoax|fabricated|altered|doctored|manipulated|miscaptioned|"
    r"misleading|incorrect|inaccurate|untrue|debunked|baseless|satire|scam|forged|"
    r"pants on fire|out of context|old video|old photo|morphed|ai[- ]generated)\b",
    re.I,
)
CONFIRM_RATING_RE = re.compile(r"\b(true|accurate|correct|verified|authentic|confirmed)\b", re.I)
MIXED_RATING_RE = re.compile(
    r"\b(mixed|mixture|half[- ]true|missing context|needs context|unproven|unverified|partially)\b",
    re.I,
)

ABBREVIATION_RE = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Prof|Sen|Gov|Gen|Lt|Col|St|Jr|Sr|vs|No|Rs|[A-Z])\."
)

# ---------------------------------------------------------------------------
# Lazy models and HTTP
# ---------------------------------------------------------------------------

_embedder = None
_whisper_model = None
_model_lock = threading.Lock()
_local = threading.local()


def get_embedder():
    """Load the sentence model on first use, so importing this module is cheap."""
    global _embedder
    if _embedder is None:
        with _model_lock:
            if _embedder is None:
                from sentence_transformers import SentenceTransformer
                _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def _session():
    """One pooled session per thread, with a short retry on transient errors."""
    session = getattr(_local, "session", None)
    if session is None:
        session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
        retry = Retry(
            total=2, connect=1, read=0, backoff_factor=0.3,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",), respect_retry_after_header=False,
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _local.session = session
    return session


def _check_public_url(url):
    """Block non-HTTP URLs and hosts that resolve to private/internal addresses.

    This does not defeat DNS rebinding; use an egress firewall if that matters.
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Only public http:// and https:// URLs are supported.")
    for info in socket.getaddrinfo(parsed.hostname, None):
        if not ipaddress.ip_address(info[4][0].split("%")[0]).is_global:
            raise ValueError("URL points to a private or internal address.")


def _safe_get_html(url, timeout=8):
    """Fetch a page with redirect checks, a size cap and a total time limit.

    Returns (final_url, text).
    """
    deadline = time.monotonic() + timeout * 1.5
    for _ in range(MAX_REDIRECTS + 1):
        _check_public_url(url)
        with _session().get(url, timeout=timeout, stream=True, allow_redirects=False) as resp:
            if resp.is_redirect:
                url = urllib.parse.urljoin(url, resp.headers["location"])
                continue
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "").lower()
            if ctype and "html" not in ctype and "text/plain" not in ctype:
                raise ValueError(f"Unsupported content type: {ctype.split(';')[0]}")
            body = bytearray()
            for chunk in resp.iter_content(65536):
                body.extend(chunk)
                if len(body) >= MAX_PAGE_BYTES or time.monotonic() > deadline:
                    break
            # requests assumes Latin-1 when no charset is sent, which garbles UTF-8.
            match = re.search(r"charset=[\"']?([\w-]+)", ctype) or re.search(
                r"charset=[\"']?([\w-]+)", body[:4096].decode("ascii", "ignore"), re.I
            )
            encoding = match.group(1) if match else "utf-8"
            try:
                return url, body.decode(encoding, "replace")
            except LookupError:
                return url, body.decode("utf-8", "replace")
    raise ValueError("Too many redirects.")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

class _FallbackParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_title = False
        self.skip_depth = 0
        self.og_title = ""
        self.meta_desc = []
        self.published = ""
        self.paragraphs = []
        self._title_parts = []
        self._p_parts = None

    @property
    def title(self):
        text = self.og_title or "".join(self._title_parts)
        return [text.strip()] if text.strip() else []

    def _flush_paragraph(self):
        if self._p_parts is not None:
            text = re.sub(r"\s+", " ", "".join(self._p_parts)).strip()
            if len(text) > 35 and len(self.paragraphs) < 20:
                self.paragraphs.append(text)
            self._p_parts = None

    def handle_starttag(self, tag, attrs):
        amap = {k: (v or "") for k, v in attrs}
        if tag in ("script", "style", "noscript", "svg"):
            self.skip_depth += 1
        elif self.skip_depth:
            return
        elif tag == "title":
            self.in_title = True
        elif tag == "p":
            self._flush_paragraph()
            self._p_parts = []
        elif tag == "meta":
            key = (amap.get("property") or amap.get("name") or "").lower()
            content = amap.get("content", "").strip()
            if not content:
                return
            if key in ("description", "og:description"):
                self.meta_desc.append(content)
            elif key == "og:title":
                self.og_title = content
            elif key in ("article:published_time", "datepublished", "pubdate"):
                self.published = self.published or content

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg"):
            self.skip_depth = max(0, self.skip_depth - 1)
        elif tag == "title":
            self.in_title = False
        elif tag == "p":
            self._flush_paragraph()

    def handle_data(self, data):
        if self.skip_depth:
            return
        if self.in_title:
            self._title_parts.append(data)
        elif self._p_parts is not None:
            self._p_parts.append(data)  # keeps text around inline links together


def _parse_page(markup):
    parser = _FallbackParser()
    try:
        parser.feed(markup[:400_000])
        parser.close()
        parser._flush_paragraph()
    except Exception:
        log.debug("HTML parse failed", exc_info=True)
    extracted = None
    if trafilatura:
        try:
            extracted = trafilatura.extract(
                markup[:400_000], include_comments=False, include_tables=False
            )
        except Exception:
            log.debug("trafilatura failed", exc_info=True)
    body = (extracted or " ".join(parser.paragraphs)).strip()
    return parser, body


def transcribe_audio(audio_path):
    global _whisper_model
    if not audio_path or not os.path.isfile(audio_path):
        return ""
    with _model_lock:
        if _whisper_model is None:
            import whisper
            _whisper_model = whisper.load_model(os.getenv("WHISPER_MODEL", "tiny"))
        result = _whisper_model.transcribe(audio_path, fp16=False)
    return result.get("text", "").strip()


def clean_social_framing(text):
    t = html.unescape(text or "").strip()
    m = re.match(r'^.+?\bon\s+(?:X|Twitter)\s*:\s*["“](.+?)["”]\s*/\s*(?:X|Twitter)\s*$', t, re.S | re.I)
    if m:
        t = m.group(1)
    t = re.sub(r"\s*/\s*(?:X|Twitter)\s*$", "", t, flags=re.I)
    t = re.sub(r"https?://t\.co/\S+", "", t)
    t = re.sub(r"pic\.(?:twitter|x)\.com/\S+", "", t)
    return re.sub(r"\s+", " ", t).strip()


def is_teaser_fragment(text):
    t = clean_social_framing(text)
    if not t or t.endswith(":") or len(t.split()) < 5:
        return True
    return not ASSERTIVE_VERBS.search(t) and not NUM_TOKEN_RE.search(t)


def _sentences(text):
    """Split into sentences without breaking on 'Dr.', 'U.S.' and similar."""
    protected = ABBREVIATION_RE.sub(lambda m: m.group(0)[:-1] + "\x00", text)
    parts = re.split(r"(?<=[.!?।])\s+|\n+", protected)
    return [p.replace("\x00", ".").strip() for p in parts if p.strip()]


def split_into_claims(text, max_claims=4):
    # Split on newlines first: clean_social_framing collapses them.
    lines = (clean_social_framing(line) for line in (text or "").split("\n"))
    claims = []
    for part in (s for line in lines if line for s in _sentences(line)):
        cleaned = re.sub(
            r"^(?:breaking|watch|exclusive|just in|update|alert)\s*[:\-]\s*", "", part, flags=re.I
        ).strip()
        if len(cleaned.split()) >= 5 and cleaned[:320] not in claims:
            claims.append(cleaned[:320])
        if len(claims) >= max_claims:
            break
    t = clean_social_framing(text)
    if not claims and len(t.split()) >= 4:
        claims.append(t[:320])
    return claims


def extract_keywords(text, max_words=7):
    words = re.findall(r"[A-Za-z0-9]+", clean_social_framing(text)[:360])
    filtered, seen = [], set()
    for w in words:
        wl = w.lower()
        if wl not in STOPWORDS and len(w) > 1 and wl not in seen:
            if w.isupper() or len(w) > 2 or w.isdigit():
                seen.add(wl)
                filtered.append(w)
    if not filtered:
        for w in words:
            wl = w.lower()
            if len(w) > 2 and wl not in seen:
                seen.add(wl)
                filtered.append(w)
    return filtered[:max_words]


def extract_entities(text):
    cleaned = clean_social_framing(text)
    multi = re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", cleaned)
    singles = re.findall(r"\b(?:[A-Z]{2,}|[A-Z][a-z]{2,})\b", cleaned)
    out, seen = [], set()
    for item in multi + singles:
        key = item.lower()
        if item not in ENTITY_STOP and key not in seen:
            seen.add(key)
            out.append(item)
    return out[:12]


def _quantities(text):
    """Return ({unit: {values}}, [years]), normalising '1,000' and 'per cent'."""
    text = text or ""
    quantities = {}
    for m in NUM_TOKEN_RE.finditer(text):
        value = m.group(1).replace(",", "")
        unit = (m.group(2) or "").lower()
        unit = {"percent": "%", "per cent": "%"}.get(unit, unit.rstrip("s"))
        if not unit and (YEAR_RE.fullmatch(value) or value in ("0", "1")):
            continue
        quantities.setdefault(unit, set()).add(value)
    return quantities, list(dict.fromkeys(YEAR_RE.findall(text)))


def extract_numbers_dates(text):
    nums = [re.sub(r"\s+", " ", m.group(0).strip().lower()) for m in NUM_TOKEN_RE.finditer(text or "")]
    years = YEAR_RE.findall(text or "")
    return list(dict.fromkeys(nums)), list(dict.fromkeys(years))


def find_discrepancies(claim_text, evidence_text):
    c_q, c_years = _quantities(claim_text)
    e_q, e_years = _quantities(evidence_text)
    notes = []

    def show(values, unit):
        sep = "" if unit in ("", "%") else " "
        return ", ".join(f"{v}{sep}{unit}" for v in sorted(values)[:3])

    for unit, c_values in c_q.items():  # only compare like with like
        e_values = e_q.get(unit)
        if e_values and not c_values & e_values:
            notes.append(
                f"Number mismatch: claim mentions {show(c_values, unit)}; "
                f"source mentions {show(e_values, unit)}."
            )
    if c_years and e_years and not set(c_years) & set(e_years):
        notes.append(
            f"Year mismatch: claim cites {', '.join(c_years[:2])}; source cites {', '.join(e_years[:2])}."
        )
    return notes


def _host(url):
    try:
        return (urllib.parse.urlparse(url or "").hostname or "").lower().removeprefix("www.")
    except ValueError:
        return ""


def _in_domains(host, domains):
    """True for the domain or its subdomains: 'sun.org' is not 'un.org'."""
    return any(host == d or host.endswith("." + d) for d in domains)


def classify_source_tier(source_name, url):
    host = _host(url)
    # A publisher name is only trusted when the URL cannot tell us who it is.
    name = ""
    if host in ("", "news.google.com"):
        name = (source_name or "").strip().lower().removeprefix("the ")
    path = urllib.parse.urlparse(url or "").path.lower()
    if (
        _in_domains(host, FACT_CHECK_DOMAINS)
        or name in FACT_CHECK_NAMES
        or ("fact-check" in path or "factcheck" in path) and _in_domains(host, FACT_CHECK_SECTION_DOMAINS)
    ):
        return "FACT_CHECKER", 1.5
    if _in_domains(host, PRIMARY_DOMAINS) or host.endswith(PRIMARY_DOMAIN_SUFFIXES):
        return "PRIMARY_OFFICIAL", 1.4
    if _in_domains(host, MAJOR_DOMAINS) or name in MAJOR_SOURCE_NAMES:
        return "MAJOR_OUTLET", 1.2
    return "NEWS_OUTLET", 0.85


def parse_pub_date(date_str):
    if not date_str:
        return None
    s = date_str.strip()
    for parse in (lambda v: datetime.fromisoformat(v.replace("Z", "+00:00")),
                  email.utils.parsedate_to_datetime):
        try:
            dt = parse(s)
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        except Exception:
            continue
    return None


def compute_age_days(date_str):
    dt = parse_pub_date(date_str)
    return None if not dt else max(0, (datetime.now(timezone.utc) - dt).days)


def compute_overlap(claim_text, doc_text):
    kw = {k.lower() for k in extract_keywords(claim_text, max_words=10)}
    doc_words = {w.lower() for w in re.findall(r"[A-Za-z0-9]+", doc_text or "")}
    shared_kw = sorted(kw & doc_words)
    kw_ratio = len(shared_kw) / max(len(kw), 1)

    ents = extract_entities(claim_text)
    doc_l = (doc_text or "").lower()
    shared_ents = [e for e in ents if re.search(rf"\b{re.escape(e.lower())}\b", doc_l)]
    ent_ratio = len(shared_ents) / len(ents) if ents else kw_ratio
    return kw_ratio, ent_ratio, shared_kw, shared_ents


def fetch_x_oembed(url):
    try:
        resp = _session().get(
            "https://publish.x.com/oembed",
            params={"url": url.strip(), "omit_script": "1"},
            timeout=8,
        )
        if resp.status_code != 200 or "json" not in resp.headers.get("content-type", "").lower():
            return {"ok": False, "error": f"X oEmbed returned HTTP {resp.status_code}."}
        data = resp.json()
        raw_html = data.get("html") or ""
        p_match = re.search(r"<p[^>]*>(.*?)</p>", raw_html, flags=re.S | re.I)
        inner = p_match.group(1) if p_match else raw_html
        inner = re.sub(r"<br\s*/?>", " ", inner, flags=re.I)
        inner = re.sub(r"<[^>]+>", "", inner)
        text = clean_social_framing(inner)
        if not text:
            return {"ok": False, "error": "Could not extract post text from X oEmbed."}
        return {
            "ok": True,
            "url": url.strip(),
            "title": "",
            "author": data.get("author_name") or "",
            "description": "",
            "combined_text": text,
            "is_x_post": True,
        }
    except Exception as exc:
        return {"ok": False, "error": f"Failed to fetch X post via oEmbed: {exc}"}


def fetch_article_text(url):
    cleaned_url = (url or "").strip()
    if urllib.parse.urlparse(cleaned_url).scheme not in ("http", "https"):
        return {"ok": False, "error": "Only http:// and https:// URLs are supported."}
    is_x = bool(X_URL_RE.match(cleaned_url))
    if is_x:
        res = fetch_x_oembed(cleaned_url)
        if res.get("ok"):
            return res
    try:
        _, markup = _safe_get_html(cleaned_url, timeout=6)
        parser, body = _parse_page(markup)
        title = clean_social_framing(" ".join(parser.title))
        desc = html.unescape(parser.meta_desc[0]).strip() if parser.meta_desc else ""
        if is_x:
            combined = clean_social_framing(title or desc or body[:500])
        else:
            combined = ". ".join(p for p in [title, desc, body[:900]] if p)
        if not combined:
            return {"ok": False, "error": "Could not extract readable text from URL."}
        return {
            "ok": True,
            "url": cleaned_url,
            "title": title,
            "description": desc,
            "combined_text": combined,
            "is_x_post": is_x,
        }
    except Exception as exc:
        return {"ok": False, "error": f"Failed to fetch URL: {exc}"}


def decode_news_url(url):
    if not url or _host(url) != "news.google.com" or gnewsdecoder is None:
        return url
    try:
        res = gnewsdecoder(url, interval=None)
        if res:
            decoded = res.get("decoded_url")
            if decoded and (res.get("status") or res.get("success")):
                return decoded
    except Exception:
        log.debug("Google News URL decode failed", exc_info=True)
    return url


def split_sentences(text):
    if not text:
        return []
    return [s for s in _sentences(re.sub(r"\s+", " ", text).strip()) if len(s) >= 35]


def fetch_passage_for_candidate(item):
    url = decode_news_url(item.get("url", ""))
    out = dict(item)
    out["url"] = url
    if url and out.get("provider") != "GoogleFactCheckAPI":
        out["source_tier"], out["tier_weight"] = classify_source_tier(out.get("source", ""), url)
    out["full_text_fetched"] = False
    out["sentences"] = split_sentences(out.get("content") or out.get("title") or "")
    if not url or _host(url) == "news.google.com":
        return out
    try:
        _, markup = _safe_get_html(url, timeout=6)
        parser, body = _parse_page(markup)
        out["published_at"] = out.get("published_at") or parser.published
        if len(body) > 80:
            out["content"] = body[:2500]
            out["sentences"] = split_sentences(body[:4500])[:28]
            out["full_text_fetched"] = True
    except Exception as exc:
        log.debug("Passage fetch failed for %s: %s", _host(url), type(exc).__name__)
    return out


# ---------------------------------------------------------------------------
# Search providers (each raises on failure so outages are reported)
# ---------------------------------------------------------------------------

def _candidate(title, source, url, published_at, content, provider, tier_url=None):
    tier, weight = classify_source_tier(source, tier_url or url)
    return {
        "title": title, "source": source, "url": url, "published_at": published_at,
        "content": content, "source_tier": tier, "tier_weight": weight, "provider": provider,
    }


def _map_claimreview_rating(rating_text):
    rt = (rating_text or "").strip()
    if not rt:
        return "NEUTRAL"
    if NEGATED_TRUE_RE.search(rt):          # "Not true" must not read as "true"
        return "FACT_CHECK_REFUTED"
    if NEGATED_FALSE_RE.search(rt) or MIXED_RATING_RE.search(rt):
        return "FACT_CHECK_MIXED"
    if REFUTE_RATING_RE.search(rt):
        return "FACT_CHECK_REFUTED"
    if CONFIRM_RATING_RE.search(rt):
        return "FACT_CHECK_VERIFIED"
    return "NEUTRAL"


def _fetch_factcheck_api(claim_text, api_key):
    if not api_key or not claim_text:
        return []
    kw = extract_keywords(claim_text, max_words=6)
    base = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    claims = []
    # Long keyword queries often match nothing, so retry with a shorter one.
    for query in dict.fromkeys([" ".join(kw) or claim_text[:120], " ".join(kw[:3])]):
        if not query:
            continue
        resp = _session().get(
            base,
            params={"query": query, "languageCode": "en", "pageSize": 6},
            headers={"X-Goog-Api-Key": api_key},  # keeps the key out of URLs and logs
            timeout=8,
        )
        resp.raise_for_status()
        claims = resp.json().get("claims", [])
        if claims:
            break
    items = []
    for c in claims:
        reviewed = (c.get("text") or "").strip()
        for rev in c.get("claimReview", []):
            pub = rev.get("publisher") or {}
            title = (rev.get("title") or reviewed).strip()
            rating = (rev.get("textualRating") or "").strip()
            items.append({
                "title": title,
                "source": (pub.get("name") or pub.get("site") or "Fact Checker").strip(),
                "url": (rev.get("url") or "").strip(),
                "published_at": rev.get("reviewDate") or c.get("claimDate") or "",
                "content": f"Reviewed claim: {reviewed}. Rating: {rating}. {title}".strip(),
                "source_tier": "FACT_CHECKER",
                "tier_weight": 1.7,
                "provider": "GoogleFactCheckAPI",
                "fact_check_rating": rating,
                "fact_check_verdict": _map_claimreview_rating(rating),
                "reviewed_claim": reviewed,
            })
    return items


def _ddgs_query(query, tag):
    items = []
    for r in DDGS(timeout=5).text(query, max_results=6) or []:
        title = (r.get("title") or "").strip()
        url = (r.get("href") or "").strip()
        if title and url:
            body = (r.get("body") or "").strip()
            items.append(_candidate(title, _host(url), url, "", f"{title}. {body}".strip(), tag))
    return items


def _fetch_newsapi(keywords, news_api_key, domains=None):
    if not news_api_key or not keywords:
        return []
    from newsapi import NewsApiClient

    client = NewsApiClient(api_key=news_api_key)
    articles = []
    # Precise AND query first; broad OR only if that finds too little.
    for query in (" AND ".join(keywords[:3]), " OR ".join(keywords[:5])):
        params = {"q": query, "language": "en", "sort_by": "relevancy", "page_size": 15}
        if domains:
            params["domains"] = ",".join(domains)
        articles = client.get_everything(**params).get("articles", [])
        if len(articles) >= 3:
            break
    items = []
    for art in articles:
        title = (art.get("title") or "").strip()
        if not title or title == "[Removed]":
            continue
        desc = (art.get("description") or "").strip()
        items.append(_candidate(
            title, ((art.get("source") or {}).get("name") or "News").strip(),
            (art.get("url") or "").strip(), art.get("publishedAt") or "",
            f"{title}. {desc}".strip(), "NewsAPI",
        ))
    return items


def _fetch_google_news_rss(keywords):
    if not keywords:
        return []
    resp = _session().get(
        "https://news.google.com/rss/search",
        params={"q": " ".join(keywords[:5]), "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
        timeout=6,
    )
    resp.raise_for_status()
    items = []
    for node in ET.fromstring(resp.content).findall("./channel/item")[:18]:
        title = (node.findtext("title") or "").strip()
        link = (node.findtext("link") or "").strip()
        source_el = node.find("source")
        src = (source_el.text or "").strip() if source_el is not None else "News"
        src_url = source_el.attrib.get("url", "") if source_el is not None else ""
        title = title.removesuffix(f" - {src}").strip()
        if title:
            items.append(_candidate(
                title, src, link, (node.findtext("pubDate") or "").strip(),
                title, "GoogleNewsRSS", tier_url=src_url or link,
            ))
    return items


def _search_all(claim, keywords, news_api_key, factcheck_api_key):
    """Run every provider in parallel. Returns (candidates, failed_provider_names)."""
    jobs = {"GoogleFactCheckAPI": (_fetch_factcheck_api, claim, factcheck_api_key)}
    if DDGS is not None:
        q = " ".join(keywords[:5])
        jobs["DDGS_FactCheck"] = (_ddgs_query, f"{q} fact check OR debunked OR fake", "DDGS_FactCheck")
        jobs["DDGS_Primary"] = (
            _ddgs_query,
            f"{q} site:gov.in OR site:reuters.com OR site:apnews.com OR site:snopes.com "
            "OR site:altnews.in OR site:boomlive.in OR site:factly.in",
            "DDGS_Primary",
        )
    jobs["NewsAPI"] = (_fetch_newsapi, keywords, news_api_key, FACT_CHECK_DOMAINS + MAJOR_DOMAINS)
    jobs["GoogleNewsRSS"] = (_fetch_google_news_rss, keywords)

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs))
    futures = {name: ex.submit(*job) for name, job in jobs.items()}
    concurrent.futures.wait(futures.values(), timeout=RETRIEVAL_DEADLINE)
    ex.shutdown(wait=False, cancel_futures=True)

    candidates, failed = [], []
    for name, future in futures.items():  # fixed order keeps dedup deterministic
        try:
            candidates.extend(future.result(timeout=0))
        except Exception as exc:
            # Log the type only: exception text can contain API keys.
            log.warning("%s failed: %s", name, type(exc).__name__)
            failed.append(name)
    return candidates, failed


def _fetch_passages(items):
    """Fetch pages in parallel; a slow page falls back to its snippet."""
    if not items:
        return []
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=len(items))
    futures = [ex.submit(fetch_passage_for_candidate, item) for item in items]
    concurrent.futures.wait(futures, timeout=PASSAGE_DEADLINE)
    ex.shutdown(wait=False, cancel_futures=True)
    results = []
    for item, future in zip(items, futures):
        try:
            results.append(future.result(timeout=0))
        except Exception:
            results.append({**item, "full_text_fetched": False,
                            "sentences": split_sentences(item.get("content", ""))})
    return results


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def _deduplicate(candidates):
    out, seen_titles, seen_urls = [], set(), set()
    for c in candidates:
        title = re.sub(r"\W+", " ", (c.get("title") or "").lower()).strip()[:65]
        url = (c.get("url") or "").split("#")[0].rstrip("/")
        if not title or title in seen_titles or (url and url in seen_urls):
            continue
        seen_titles.add(title)
        if url:
            seen_urls.add(url)
        out.append(c)
    return out


def _rejection_reason(item):
    if item["similarity"] < 0.34:
        return f"Low semantic similarity ({int(item['similarity'] * 100)}%)"
    if item.get("source_tier") == "FACT_CHECKER":
        return None
    if item["kw_count"] < 2 and not item["shared_entities"]:
        return "Insufficient keyword or entity overlap with the claim"
    if (item.get("source_tier") != "PRIMARY_OFFICIAL"
            and item["entity_overlap"] < 0.25 and item["similarity"] < 0.50):
        return "Unrelated entities or subject matter"
    if item["age_days"] is not None and item["age_days"] > 180:
        return f"Stale article ({item['age_days']} days old, non-fact-check)"
    return None


def _same_claim(claim, reviewed, similarity):
    """A rating only transfers if the fact-checker reviewed this same statement."""
    if similarity < FACT_CHECK_MATCH_THRESHOLD:
        return False
    if bool(NEGATION_RE.search(claim)) != bool(NEGATION_RE.search(reviewed)):
        return False
    return not find_discrepancies(claim, reviewed)


def _entry(item, **overrides):
    entry = {
        "title": item["title"],
        "source": item["source"],
        "url": item["url"],
        "published_at": item.get("published_at", ""),
        "age_days": item.get("age_days"),
        "source_tier": item["source_tier"],
        "tier_weight": item["tier_weight"],
        "provider": item["provider"],
        "similarity": item["similarity"],
        "entity_overlap": item["entity_overlap"],
        "shared_entities": item["shared_entities"],
        "full_text_fetched": item.get("full_text_fetched", False),
        "quote": item.get("content", "")[:280],
        "stance": "NEUTRAL",
        "confidence": 0.5,
        "discrepancies": [],
        "fact_check_rating": item.get("fact_check_rating"),
        "reviewed_claim": item.get("reviewed_claim"),
        "why": "",
    }
    entry.update(overrides)
    return entry


def _empty_result(failed=()):
    return {
        "contradicting": [], "supporting": [], "context": [], "rejected": [],
        "fact_checks_found": 0, "sources_failed": list(failed),
    }


def gather_and_dissect_evidence(claim_text, news_api_key, factcheck_api_key, select_evidence_fn, max_fetch=6):
    claim = clean_social_framing(claim_text)[:600]
    keywords = extract_keywords(claim, max_words=6)
    if not claim or not keywords:
        return _empty_result()

    candidates, failed = _search_all(claim, keywords, news_api_key, factcheck_api_key)
    candidates = _deduplicate(candidates)
    if not candidates:
        return _empty_result(failed)

    from sentence_transformers import util

    embedder = get_embedder()
    # For rated fact-checks, compare against the reviewed claim itself.
    texts = [c.get("reviewed_claim") or c["content"] for c in candidates]
    embs = embedder.encode([claim] + texts, convert_to_tensor=True)
    sims = util.cos_sim(embs[0], embs[1:])[0].tolist()

    accepted, rejected = [], []
    for item, sim in zip(candidates, sims):
        kw_ratio, ent_ratio, shared_kw, shared_ents = compute_overlap(
            claim, f"{item['title']} {item['content']}"
        )
        item = {
            **item,
            "similarity": round(float(sim), 3),
            "kw_count": len(shared_kw),
            "kw_overlap": round(kw_ratio, 2),
            "entity_overlap": round(ent_ratio, 2),
            "shared_entities": shared_ents[:5],
            "age_days": compute_age_days(item.get("published_at", "")),
        }
        reason = _rejection_reason(item)
        if reason:
            rejected.append({
                "title": item["title"], "source": item["source"], "url": item["url"],
                "published_at": item.get("published_at", ""), "reason": reason,
            })
        else:
            accepted.append(item)

    accepted.sort(
        key=lambda x: (
            x["source_tier"] == "FACT_CHECKER",
            x["source_tier"] == "PRIMARY_OFFICIAL",
            x["similarity"] * 0.65 + x["entity_overlap"] * 0.35,
        ),
        reverse=True,
    )

    contradicting, supporting, context = [], [], []
    fact_checks_found = 0

    # Rated fact-checks need no page download or NLI pass.
    unrated = []
    for item in accepted:
        verdict = item.get("fact_check_verdict")
        if verdict in (None, "NEUTRAL"):
            unrated.append(item)
            continue
        rating = item["fact_check_rating"]
        if not _same_claim(claim, item.get("reviewed_claim") or "", item["similarity"]):
            context.append(_entry(
                item,
                why=f"Related fact-check (rated '{rating}'), but it reviewed a different or "
                    "differently worded claim, so the rating was not applied.",
            ))
            continue
        fact_checks_found += 1
        bucket = {"FACT_CHECK_REFUTED": contradicting, "FACT_CHECK_VERIFIED": supporting}.get(verdict, context)
        overrides = {"stance": verdict, "why": f"Fact-check publisher rated this claim '{rating}'."}
        if verdict != "FACT_CHECK_MIXED":
            overrides["confidence"] = 0.90
        bucket.append(_entry(item, **overrides))

    to_fetch, leftover, per_domain = [], [], {}
    for item in unrated:
        # Google News links all share one host, so group those by publisher name.
        host = _host(item["url"])
        key = host if host and host != "news.google.com" else item["source"].lower()
        if len(to_fetch) < max_fetch and per_domain.get(key, 0) < MAX_PER_DOMAIN:
            per_domain[key] = per_domain.get(key, 0) + 1
            to_fetch.append(item)
        else:
            leftover.append(item)

    for item in _fetch_passages(to_fetch):
        item["age_days"] = compute_age_days(item.get("published_at", ""))  # page may supply a date
        evidence = select_evidence_fn(
            claim, item.get("sentences") or [item["content"]], embedder, max_sentences=2
        )
        stance, confidence = evidence["stance"], evidence["confidence"]
        quote = evidence["quote"] or item.get("content", "")[:280]
        entry = _entry(
            item, quote=quote, stance=stance, confidence=confidence,
            discrepancies=find_discrepancies(claim, quote),
        )

        is_fc = item["source_tier"] == "FACT_CHECKER"
        strong_match = (
            item["similarity"] >= 0.44
            or item["entity_overlap"] >= 0.35
            or item["source_tier"] in ("FACT_CHECKER", "PRIMARY_OFFICIAL")
        )
        not_stale = is_fc or item["age_days"] is None or item["age_days"] <= 120

        if stance == "CONTRADICTS" and confidence >= 0.72 and strong_match and not_stale:
            why = [f"Extracted passage contradicts the claim ({int(confidence * 100)}% NLI confidence)."]
            why.extend(entry["discrepancies"])
            if not item.get("full_text_fetched"):
                why.append("Based on search snippet/headline because full page text could not be fetched.")
            entry["why"] = " ".join(why)
            contradicting.append(entry)
        elif stance == "CORROBORATES" and is_fc:
            # Debunk articles restate the rumour, which NLI reads as support.
            entry["why"] = "Fact-check article repeats the claim; without a rating this is not counted as support."
            context.append(entry)
        elif stance == "CORROBORATES" and confidence >= 0.65 and strong_match and not_stale:
            label = "Full article passage" if item.get("full_text_fetched") else "Headline/snippet"
            entry["why"] = f"{label} supports the claim ({int(confidence * 100)}% NLI confidence)."
            supporting.append(entry)
        else:
            entry["why"] = (
                "Not counted: confidence, recency, or entity overlap was too low."
                if stance in ("CONTRADICTS", "CORROBORATES")
                else "Provides related background context without clearly proving or disproving the claim."
            )
            context.append(entry)

    context.extend(
        _entry(item, quote=item.get("content", "")[:240],
               why="Additional related coverage (body text not deeply parsed to keep CPU analysis fast).")
        for item in leftover[:4]
    )

    contradicting.sort(key=lambda x: (x["tier_weight"], x["confidence"]), reverse=True)
    supporting.sort(key=lambda x: (x["tier_weight"], x["confidence"]), reverse=True)
    context.sort(key=lambda x: (x["tier_weight"], x["similarity"]), reverse=True)

    return {
        "contradicting": contradicting,
        "supporting": supporting,
        "context": context[:6],
        "rejected": rejected[:10],
        "fact_checks_found": fact_checks_found,
        "sources_failed": failed,
    }
