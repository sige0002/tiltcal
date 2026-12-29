"""Optional end-to-end checks of the standalone HTML against the released tables."""

import argparse
import csv
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
CHECKS = """
() => {
 const reports = [];
 const fire=(key, value, kind='input')=>{
   const select=document.getElementById(key);
   select.value=value;
   select.dispatchEvent(new Event(kind));
 };
 for (const [id,group] of groups.entries()){
  fire('group',id,'change');
  for (const own of [...$('own').options].map(o=>o.value)){
   fire('own',own);
   for (const roi of ['all','center','outer']){
    fire('roi',roi);
    for(const control of [...$('method').options].map(o=>o.value)){
     fire('method',control);
     reports.push([group[0],group[4]||'all',roi,own,control,
      ...['n0','n1','v0','v1','paired'].map(k=>$(k).textContent)]);
    }
   }
  }
 }
 return reports;
}
"""


def run(folder, page):
    with (folder / "regions.csv").open() as f:
        table = {}
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in ("cohort", "subset", "region", "mode", "comparison"))
            assert key not in table
            trial = row["trials"]
            count = [
                f"{row[k]} / {trial}"
                for k in ("mode_within_10", "other_within_10", "mode_valid", "other_valid")
            ]
            common, a, b = (int(row[k]) for k in ("paired", "mode_max_lower", "other_max_lower"))
            pair = f"Smaller maximum on {common} shared grids · TiltCal {a} · comparison {b} · tied {common - a - b}"
            table[key] = [*count, pair]
    actual = page.evaluate(CHECKS)
    for g, s, region, own, other, *values in actual:
        key = (g, s, region, own, other)
        assert table.pop(key) == values, (key, values)
    assert not table, list(table)[:2]
    print(f"{len(actual)} comparisons matched")

    page.click("#reset")
    page.fill("#depth", "")
    page.select_option("#group", label="ETH3D · training")
    assert page.is_hidden("#results") and page.is_visible("#invalid")
    page.fill("#depth", "500")
    assert page.is_visible("#results") and page.inner_text("#n0").endswith("/ 61")
    page.select_option("#clip", "45")
    page.click("#reset")
    initial = page.inner_text("#n0")
    page.fill("#depth", "1000")
    assert page.inner_text("#n0") != initial
    page.fill("#budget", "20")
    assert page.inner_text("#n0") == initial
    page.click("#worse")
    assert page.evaluate(
        "rows[index].grid[1] && (!rows[index].grid[0] || rows[index].max[1]<rows[index].max[0])"
    )
    page.select_option("#clip", "1")
    page.select_option("#roi", "outer")
    link = page.locator("#share").evaluate("a=>a.href")
    page.goto("about:blank")
    page.goto(link)
    assert page.input_value("#clip") == "1"
    assert page.input_value("#depth") == "1000"
    assert page.input_value("#budget") == "20"
    assert page.input_value("#roi") == "outer"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "release")
    parser.add_argument("--executable")
    args = parser.parse_args()
    url = (HERE.parents[1] / "docs" / "compare.html").resolve().as_uri()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.executable)
        issues = []
        for width in (1240, 360):
            page = browser.new_page(viewport=dict(width=width, height=900))
            page.on("pageerror", lambda exc: issues.append(str(exc)))
            page.goto(url + "#TUM-VI-later/fisheye/FISH4_BA")
            assert page.input_value("#method") == "FISH4_BA"
            assert page.input_value("#own") == "fisheye"
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            if width > 500:
                run(args.root, page)
            page.goto("about:blank")
            page.goto(url + "#%xx/a/%3Cscript%3E")
            assert page.input_value("#group") == "0"
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.close()
        browser.close()
        assert not issues, issues[:2]


if __name__ == "__main__":
    main()
