import os
import re
import time
from typing import Dict, List, Optional, Set, Tuple

import requests
import pandas as pd
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse


# -----------------------------
# CONFIG
# -----------------------------
TARGET_COUNT: int = 50
SERPAPI_KEY: Optional[str] = os.getenv("SERPAPI_KEY")
FB_GRAPH_TOKEN: Optional[str] = os.getenv("FB_GRAPH_TOKEN")  # optional, not used currently

SEARCH_ZONES: List[str] = [
    # EST states
    "Florida",
    "Georgia",
    "New York",
    "New Jersey",
    "Pennsylvania",
    "North Carolina",
    "South Carolina",
    "Virginia",
    "Michigan",
    "Ohio",
    # CST states
    "Texas",
    "Illinois",
    "Louisiana",
    "Alabama",
    "Mississippi",
    "Tennessee",
    "Arkansas",
    "Missouri",
    "Wisconsin",
    "Minnesota",
]

GENERIC_EMAIL_PREFIXES: List[str] = [
    "info@",
    "contact@",
    "support@",
    "hello@",
    "admin@",
    "office@",
]

HTTP_TIMEOUT_SECONDS: int = 15
MAX_CONTACT_PAGES_TO_SCAN: int = 3


# -----------------------------
# HELPERS
# -----------------------------
def create_http_session() -> requests.Session:
    session = requests.Session()
    # Reasonable default headers to reduce blocks
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    return session


def ddg_search(session: requests.Session, query: str, num: int = 10) -> List[Dict[str, str]]:
    """DuckDuckGo lite HTML fallback search that doesn't require an API key."""
    url = "https://lite.duckduckgo.com/lite/"
    params = {"q": query}
    try:
        html = fetch_html(session, f"{url}?q={requests.utils.quote(query)}")
        if not html:
            return []
        soup = BeautifulSoup(html, "html.parser")
        results: List[Dict[str, str]] = []
        for a in soup.find_all("a", class_="result-link"):
            link = a.get("href")
            title = a.get_text(strip=True)
            if link and title:
                results.append({"title": title, "link": link, "snippet": ""})
            if len(results) >= num:
                break
        return results
    except Exception:
        return []


def google_search(query: str, num: int = 10, start: int = 0) -> List[Dict[str, str]]:
    """Use SerpAPI to search for firms and return a subset of fields.

    Falls back to DuckDuckGo if SERPAPI_KEY is not set.
    """
    if not SERPAPI_KEY:
        # Fallback
        session = create_http_session()
        return ddg_search(session, query, num=num)

    url = "https://serpapi.com/search.json"
    params = {
        "engine": "google",
        "q": query,
        "api_key": SERPAPI_KEY,
        "num": num,
        "start": start,
        # Narrow results a bit to actual websites
        "filter": "1",
    }

    try:
        resp = requests.get(url, params=params, timeout=HTTP_TIMEOUT_SECONDS)
    except Exception as exc:
        print(f"[WARN] SerpAPI request failed: {exc}")
        return []

    try:
        data = resp.json()
    except Exception:
        print("[WARN] SerpAPI returned non-JSON response")
        return []

    if "error" in data:
        print(f"[WARN] SerpAPI error: {data.get('error')}")
        return []

    results: List[Dict[str, str]] = []
    for r in data.get("organic_results", []) or []:
        link = r.get("link")
        title = r.get("title")
        snippet = r.get("snippet", "")
        if not link or not title:
            continue
        results.append({"title": title, "link": link, "snippet": snippet})
    return results


def fetch_html(session: requests.Session, url: str) -> Optional[str]:
    try:
        response = session.get(url, timeout=HTTP_TIMEOUT_SECONDS)
        if response.status_code >= 400:
            return None
        return response.text
    except Exception:
        return None


def is_same_domain(url_a: str, url_b: str) -> bool:
    try:
        a = urlparse(url_a)
        b = urlparse(url_b)
        return a.netloc == b.netloc
    except Exception:
        return False


def find_candidate_internal_pages(soup: BeautifulSoup, base_url: str) -> List[str]:
    """Find likely contact/about pages to scan for emails/social links."""
    candidates: List[str] = []
    wanted_keywords = ["contact", "about", "team", "who-we-are", "get-in-touch"]
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith("mailto:") or href.startswith("tel:"):
            continue
        absolute = urljoin(base_url, href)
        if not is_same_domain(absolute, base_url):
            continue
        if any(word in absolute.lower() for word in wanted_keywords):
            candidates.append(absolute)
    # Preserve order but unique
    seen: Set[str] = set()
    unique_candidates: List[str] = []
    for c in candidates:
        if c not in seen:
            unique_candidates.append(c)
            seen.add(c)
    return unique_candidates[:MAX_CONTACT_PAGES_TO_SCAN]


def extract_emails_and_phones_from_text(text: str) -> Tuple[List[str], List[str]]:
    emails = list(
        set(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text or ""))
    )
    phones = list(
        set(re.findall(r"\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", text or ""))
    )
    return emails, phones


def choose_best_email(emails: List[str]) -> Optional[str]:
    if not emails:
        return None
    # Prefer non-generic emails; fall back to generic if needed
    non_generic = [e for e in emails if not any(e.lower().startswith(p) for p in GENERIC_EMAIL_PREFIXES)]
    return (non_generic[0] if non_generic else emails[0]) if emails else None


def extract_contact_info(session: requests.Session, url: str) -> Optional[Dict[str, Optional[str]]]:
    """Scrape a firm's site for email, phone, social links. Scans main page and a few internal contact pages."""
    html = fetch_html(session, url)
    if not html:
        return None
    soup = BeautifulSoup(html, "html.parser")

    all_emails: Set[str] = set()
    all_phones: Set[str] = set()
    facebook_url: Optional[str] = None
    linkedin_url: Optional[str] = None

    # Extract from main page text
    text = soup.get_text(" ", strip=True)
    emails, phones = extract_emails_and_phones_from_text(text)
    all_emails.update(emails)
    all_phones.update(phones)

    # mailto and tel links
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.lower().startswith("mailto:"):
            email_addr = href.split(":", 1)[1]
            if email_addr:
                all_emails.add(email_addr)
        if href.lower().startswith("tel:"):
            tel = href.split(":", 1)[1]
            if tel:
                all_phones.add(tel)
        if ("facebook.com" in href) and not facebook_url:
            facebook_url = href
        if ("linkedin.com" in href) and not linkedin_url:
            linkedin_url = href

    # Scan candidate internal pages for richer contact info
    for candidate_url in find_candidate_internal_pages(soup, url):
        html_candidate = fetch_html(session, candidate_url)
        if not html_candidate:
            continue
        soup_c = BeautifulSoup(html_candidate, "html.parser")
        text_c = soup_c.get_text(" ", strip=True)
        emails_c, phones_c = extract_emails_and_phones_from_text(text_c)
        all_emails.update(emails_c)
        all_phones.update(phones_c)
        for a in soup_c.find_all("a", href=True):
            href = a["href"].strip()
            if href.lower().startswith("mailto:"):
                email_addr = href.split(":", 1)[1]
                if email_addr:
                    all_emails.add(email_addr)
            if href.lower().startswith("tel:"):
                tel = href.split(":", 1)[1]
                if tel:
                    all_phones.add(tel)
            if ("facebook.com" in href) and not facebook_url:
                facebook_url = href
            if ("linkedin.com" in href) and not linkedin_url:
                linkedin_url = href

    emails_list = sorted(all_emails)
    phones_list = sorted(all_phones)

    return {
        "emails": emails_list,
        "phones": phones_list,
        "facebook": facebook_url,
        "linkedin": linkedin_url,
    }


# -----------------------------
# MAIN PIPELINE
# -----------------------------
def compile_adjusters(target_count: int = TARGET_COUNT) -> List[Dict[str, str]]:
    session = create_http_session()
    records: List[Dict[str, str]] = []
    seen_domains: Set[str] = set()

    for state in SEARCH_ZONES:
        if len(records) >= target_count:
            break

        # Phrase designed to surface independent public adjusters with a state qualifier
        query = f"\"independent\" public adjuster {state}"
        results = google_search(query, num=20)

        for r in results:
            if len(records) >= target_count:
                break

            website_url = r["link"]
            parsed = urlparse(website_url)
            if not parsed.scheme.startswith("http"):
                continue
            if parsed.netloc in seen_domains:
                continue

            info = extract_contact_info(session, website_url)
            if not info:
                continue

            best_email = choose_best_email(info.get("emails", []))
            phone = info.get("phones", [None])
            best_phone = phone[0] if phone else None

            # Relaxed criteria: require an email OR a phone, and at least one social if available.
            if not best_email and not best_phone:
                continue

            records.append(
                {
                    "Firm": r.get("title", ""),
                    "Website": website_url,
                    "Email": best_email or "",
                    "Phone": best_phone or "",
                    "Facebook": info.get("facebook") or "",
                    "LinkedIn": info.get("linkedin") or "",
                    "State": state,
                    "Notes": r.get("snippet", ""),
                }
            )
            seen_domains.add(parsed.netloc)

            # Be polite between site requests
            time.sleep(0.5)

        # Small pause between state queries
        time.sleep(0.8)

    return records


if __name__ == "__main__":
    rows = compile_adjusters()
    df = pd.DataFrame(rows)
    os.makedirs("out", exist_ok=True)
    csv_path = os.path.join("out", "public_adjusters_est_cst.csv")
    xlsx_path = os.path.join("out", "public_adjusters_est_cst.xlsx")
    df.to_csv(csv_path, index=False)
    try:
        df.to_excel(xlsx_path, index=False)
    except Exception as exc:
        print(f"[WARN] Failed to write Excel file: {exc}")
    print(df.head())

