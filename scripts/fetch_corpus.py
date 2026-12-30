"""Download the public articles of Motive's help center through its public Zendesk Help Center API.

Nothing here is committed: the article text belongs to Motive. Only article ids, URLs and the questions written
about them are kept in the repository, so anyone can rebuild the corpus by running this script.
One request per page of 100 articles, one second apart.
"""
import json, sys, time, urllib.request
from pathlib import Path

BASE = "https://helpcenter.gomotive.com/api/v2/help_center/en-us"
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
UA = {"User-Agent": "Mozilla/5.0 (retrieval benchmark; public help articles only)"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def paged(kind):
    out, url = [], f"{BASE}/{kind}.json?per_page=100"
    while url:
        j = get(url)
        out += j[kind]
        url = j.get("next_page")
        print(f"{kind}: {len(out)} of {j.get('count')}", file=sys.stderr)
        time.sleep(1.0)
    return out


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for kind in ("categories", "sections", "articles"):
        (RAW / f"{kind}.json").write_text(json.dumps(paged(kind)))
    (RAW / "fetched_at.txt").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
