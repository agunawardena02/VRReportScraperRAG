import time
import requests
from bs4 import BeautifulSoup
import pandas as pd


URL = "https://www.veriteresearch.org/services-and-products/research-outputs/research-reports/"
OUTPUT_XLSX = "verite_research_reports.xlsx"
OUTPUT_XLSX_WITH_DESC = "verite_research_reports_with_descriptions.xlsx"

# Structured selectors: report cards are Elementor post widgets (article.elementor-post).
REPORT_CARD_SELECTOR = "article.elementor-post"
TITLE_SELECTOR = "h3.elementor-post__title"
DATE_SELECTOR = "span.elementor-post-date"
READ_MORE_SELECTOR = "a.elementor-post__read-more"

DELAY_BETWEEN_REQUESTS = 0.8  # seconds, be polite to the server


# Max length for description (full paragraph(s); some reports are long).
DESCRIPTION_MAX_LENGTH = 50_000


def _get_description(soup: BeautifulSoup) -> str:
    """
    Extract full description paragraph(s) from the report detail page (Read More page).
    Only body text; no headings. If there is effectively no body content, return "".
    """
    # 1. Main content: all <p> only (no h1/h2/h3) from likely content containers
    for sel in [
        ".entry-content",
        "article .elementor-widget-text-editor",
        "article .elementor-widget-theme-post-content",
        "[class*='elementor-widget-text']",
        "main",
        "article",
    ]:
        container = soup.select_one(sel)
        if not container:
            continue
        parts = []
        for p in container.find_all("p"):
            text = p.get_text(separator=" ", strip=True)
            if text:
                parts.append(text)
        total_len = sum(len(t) for t in parts)
        # Treat tiny / label-only content as "no description"
        if parts and total_len > 150:
            return "\n\n".join(parts)[:DESCRIPTION_MAX_LENGTH]

    # 2. Elementor often puts body text in div.elementor-text-editor (no <p>)
    for div in soup.select(".elementor-text-editor, .elementor-widget-container"):
        text = div.get_text(separator=" ", strip=True)
        if len(text) > 200 and "download" not in text.lower()[:150]:
            return text[:DESCRIPTION_MAX_LENGTH]

    # 3. Largest block of paragraphs (handles non-standard layout)
    best = []
    for container in soup.select("div[class*='elementor'], div.entry-content, main, article"):
        if container.find_parent("header") or container.find_parent("footer") or container.find_parent("nav"):
            continue
        parts = [p.get_text(separator=" ", strip=True) for p in container.find_all("p") if p.get_text(strip=True)]
        total_len = sum(len(t) for t in parts)
        if total_len <= 150:
            continue
        if len(parts) > len(best):
            best = parts
    if best:
        return "\n\n".join(best)[:DESCRIPTION_MAX_LENGTH]

    # 4. No substantial body content found: treat as "no description"
    return ""


def scrape_reports():
    try:
        resp = requests.get(URL, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise SystemExit(
            f"Could not reach {URL}\n"
            "Check: internet connection, firewall, VPN, or proxy.\n"
            f"Error: {e}"
        ) from e

    soup = BeautifulSoup(resp.text, "html.parser")

    records = []
    for card in soup.select(REPORT_CARD_SELECTOR):
        title_el = card.select_one(TITLE_SELECTOR)
        date_el = card.select_one(DATE_SELECTOR)
        if not title_el or not date_el:
            continue
        title = title_el.get_text(strip=True)
        pub_date = date_el.get_text(strip=True)
        if not title:
            continue
        records.append(
            {
                "Title": title,
                "Publishing Date": pub_date,
            }
        )

    if not records:
        raise RuntimeError("No report records were found — page structure may have changed.")

    df = pd.DataFrame(records)
    df.to_excel(OUTPUT_XLSX, index=False)
    print(f"Saved {len(df)} records to '{OUTPUT_XLSX}'")
    return records


def scrape_reports_with_descriptions() -> None:
    """Scrape listing, then visit each 'Read More' link to get description; save to separate Excel."""
    try:
        resp = requests.get(URL, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise SystemExit(
            f"Could not reach {URL}\n"
            "Check: internet connection, firewall, VPN, or proxy.\n"
            f"Error: {e}"
        ) from e

    soup = BeautifulSoup(resp.text, "html.parser")
    session = requests.Session()
    records = []

    for card in soup.select(REPORT_CARD_SELECTOR):
        title_el = card.select_one(TITLE_SELECTOR)
        date_el = card.select_one(DATE_SELECTOR)
        link_el = card.select_one(READ_MORE_SELECTOR)
        if not title_el or not date_el or not link_el:
            continue
        title = title_el.get_text(strip=True)
        pub_date = date_el.get_text(strip=True)
        report_url = link_el.get("href", "").strip()
        if not title or not report_url:
            continue

        time.sleep(DELAY_BETWEEN_REQUESTS)
        try:
            r = session.get(report_url, timeout=15)
            r.raise_for_status()
            page_soup = BeautifulSoup(r.text, "html.parser")
            description = _get_description(page_soup)
        except requests.RequestException:
            description = ""

        records.append(
            {
                "Title": title,
                "Publishing Date": pub_date,
                "Description": description,
            }
        )
        print(f"  {len(records)}: {title[:50]}...")

    if not records:
        raise RuntimeError("No report records were found — page structure may have changed.")

    df = pd.DataFrame(records)
    df.to_excel(OUTPUT_XLSX_WITH_DESC, index=False)
    print(f"Saved {len(df)} records to '{OUTPUT_XLSX_WITH_DESC}'")


if __name__ == "__main__":
    scrape_reports()
    print("\nScraping descriptions (Read More)...")
    scrape_reports_with_descriptions()

