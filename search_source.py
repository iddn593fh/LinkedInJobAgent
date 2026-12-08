"""Collect paginated job cards from LinkedIn guest search."""
import os
import re
from urllib.parse import unquote

import yaml
from bs4 import BeautifulSoup

from linkedin_http import Stop
from logutil import log

SEARCH_URL = "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"
PAGE_SIZE = 10
URN_RE = re.compile(r"jobPosting:(\d+)")
JOB_ID_RE = re.compile(r"/jobs/view/(?:[^/?#&\s]*?-)?(\d{6,})")


def job_id_from_href(href):
    """Find /jobs/view/<id> in a possibly tracking-wrapped, URL-encoded href."""
    h = href or ""
    for _ in range(4):
        m = JOB_ID_RE.search(h)
        if m:
            return m.group(1)
        decoded = unquote(h)
        if decoded == h:
            break
        h = decoded
    return None


def canonical_url(job_id):
    return f"https://www.linkedin.com/jobs/view/{job_id}/"


def _text(node):
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip() if node else None


def parse_search_html(html):
    """Cards from one page of guest search results: job_id, title, company, location,
    salary_text, posted, url."""
    soup = BeautifulSoup(html or "", "html.parser")
    cards = []
    for card in soup.select(".base-search-card, .job-search-card"):
        jid = None
        m = URN_RE.search(card.get("data-entity-urn") or "")
        if m:
            jid = m.group(1)
        else:
            a = card.select_one("a.base-card__full-link, a[href*='/jobs/view/']")
            jid = job_id_from_href(a["href"]) if a else None
        title = _text(card.select_one(".base-search-card__title"))
        if not jid or not title:
            continue
        posted = card.select_one("time")
        cards.append({
            "job_id": jid,
            "title": title,
            "company": _text(card.select_one(".base-search-card__subtitle")),
            "location": _text(card.select_one(".job-search-card__location")),
            "salary_text": _text(card.select_one(".job-search-card__salary-info")),
            "posted": posted.get("datetime") if posted else None,
            "url": canonical_url(jid),
        })
    # One card element can match both selectors; keep the first per ID.
    seen, out = set(), []
    for c in cards:
        if c["job_id"] not in seen:
            seen.add(c["job_id"])
            out.append(c)
    return out


def load_searches(path=None):
    path = path or os.environ.get("JOBAGENT_SEARCHES",
                                  os.path.join(os.path.dirname(os.path.abspath(__file__)), "searches.yaml"))
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    defaults = data.get("defaults") or {}
    return [{**defaults, **s} for s in (data.get("searches") or [])]


def search_params(search, hours, start):
    p = {"keywords": search["keywords"], "f_TPR": f"r{int(hours) * 3600}", "start": start}
    if search.get("geo_id"):
        p["geoId"] = str(search["geo_id"])
    elif search.get("location"):
        p["location"] = search["location"]
    if search.get("remote"):
        p["f_WT"] = "2"
    return p


RETRY_COOLDOWN = (120.0, 180.0)   # seconds before resuming searches cut short by 429s


class _Search:
    """One search's paging state, so a search cut short by 429s can resume where it stopped."""

    def __init__(self, s, max_pages):
        self.s = s
        self.max_pages = int(s.get("max_pages", max_pages))
        self.next_page = 0
        self.ids = set()
        self.info = {"keywords": s["keywords"], "pages": 0, "cards": 0, "capped": False,
                     "stopped": None}


def _page_through(client, st, hours, cards, first_delay):
    """Fetch st's pages from st.next_page on; first_delay applies to the first request only.
    Returns "throttled" when a page was skipped after its 429 retries (st.next_page is that
    page), else "done". Stop propagates."""
    delay = first_delay
    while st.next_page < st.max_pages:
        html = client.get(SEARCH_URL, search_params(st.s, hours, st.next_page * PAGE_SIZE), delay=delay)
        delay = None
        if html is None:
            return "throttled" if client.throttled else "done"
        page_cards = parse_search_html(html)
        got = [c for c in page_cards if c["job_id"] not in st.ids]
        st.info["pages"] += 1
        st.next_page += 1
        for c in got:
            st.ids.add(c["job_id"])
            c["source"] = f"search:{st.s['keywords']}"
        cards.extend(got)
        st.info["cards"] += len(got)
        if len(page_cards) < PAGE_SIZE or not got:
            return "done"
    st.info["capped"] = True           # hit max_pages: more results may exist
    return "done"


def run_searches(client, searches, hours, max_pages, search_delay=None):
    """Page through each search until it runs dry. Returns (cards, per_search).

    A search ends on a short page, a page with no job IDs not already seen in this search
    (LinkedIn sometimes repeats results), or max_pages (a search may set its own max_pages).
    Results are relevance-ranked and broad terms rarely run dry, so the cap is what usually
    ends it. Before the first page of every search after the first, wait search_delay instead
    of the client's page delay.

    A page still 429 after its retries does not abandon the search: once every search has had
    its turn, wait RETRY_COOLDOWN and resume each cut-short search from the skipped page, once
    (2026-12-08: from Dec 4 on, 429s wiped out whole top-page searches on most runs). Any Stop
    (block, time budget) ends all searching; cards gathered so far are kept.
    """
    cards = []
    states = [_Search(s, max_pages) for s in searches]
    retry = []
    current = None
    try:
        for i, st in enumerate(states):
            current = st
            if _page_through(client, st, hours, cards, search_delay if i > 0 else None) == "throttled":
                retry.append(st)
                log(f"search {st.s['keywords']!r} cut short by 429s at page {st.next_page + 1}, "
                    "resuming after the other searches")
            else:
                log(f"search {st.s['keywords']!r} done: {st.info['cards']} cards in {st.info['pages']} page(s)")
        for st in retry:
            current = st
            st.info["resumed"] = True
            if _page_through(client, st, hours, cards, RETRY_COOLDOWN) == "throttled":
                st.info["throttled"] = True    # rest of this search skipped: 429s twice
            log(f"search {st.s['keywords']!r} resumed: {st.info['cards']} cards in "
                f"{st.info['pages']} page(s){' (still throttled)' if st.info.get('throttled') else ''}")
    except Stop:
        current.info["stopped"] = client.stop_reason()
        for st in states[states.index(current) + 1:]:
            if st.info["pages"] == 0 and st not in retry:
                st.info["stopped"] = "not run"
    return cards, [st.info for st in states]
