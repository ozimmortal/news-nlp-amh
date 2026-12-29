"""Human rating sheet for summaries: create it, then count the ratings.

Needs ``openpyxl``. Run from the repository root:

    python -m evaluation.human make     # writes the Excel sheet and its hidden key
    python -m evaluation.human score    # after rating: results per method

Each article is shown with three summaries (human, TF-IDF, and mT5) in mixed order. The
sheet does not say which method wrote a summary, so raters cannot favor one. The key file
does, so raters should not open it, but it is needed to count the ratings.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

from evaluation.rouge import confidence_interval
from utils.loader import load_data

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SHEET = REPO_ROOT / "annotations" / "summary_rating_sheet.xlsx"
DEFAULT_RESULTS = REPO_ROOT / "outputs" / "evaluation_human.json"
SUMMARY_FILES = {
    "tfidf_position": REPO_ROOT / "outputs" / "summaries_tfidf_position.jsonl",
    "mt5": REPO_ROOT / "outputs" / "summaries_mt5.jsonl",
}
METHODS = ("human", *SUMMARY_FILES)
# Allowed answers for the two questions. The Excel lists and the scoring both use them.
FACTS = ("True", "False", "Not in article")
QUALITY = ("Good", "OK", "Bad")
HEADERS = ("No.", "Article", "Code", "Summary", "Facts", "Quality", "Comment (optional)")
RATING_SHEET = "Ratings"


def key_path(sheet: Path) -> Path:
    """Path of the file that says which method wrote each summary."""
    return sheet.with_name(sheet.stem + "_key.json")


def pick_items(num_articles: int, seed: int) -> list[dict[str, object]]:
    """Pick random test articles and put each article's summaries in random order."""
    predictions = {}
    for method, path in SUMMARY_FILES.items():
        lines = path.read_text(encoding="utf-8").splitlines()
        predictions[method] = {r["id"]: r["prediction"] for r in map(json.loads, lines)}

    # The fixed seed makes the same command always produce the same sheet.
    rng = random.Random(seed)
    documents = rng.sample(load_data("test"), num_articles)
    # Use every order equally often, so no method gets a better position in the sheet.
    all_orders = list(permutations(METHODS))
    orders = [all_orders[i % len(all_orders)] for i in range(num_articles)]
    rng.shuffle(orders)
    items = []
    for number, (doc, order) in enumerate(zip(documents, orders), start=1):
        summaries = {"human": doc["summary"]}
        summaries.update({method: predictions[method][doc["id"]] for method in SUMMARY_FILES})
        items.append(
            {
                "number": number,
                "id": doc["id"],
                "text": doc["text"],
                "summaries": [
                    {"code": f"{number}{letter}", "method": m, "text": " ".join(summaries[m].split())}
                    for letter, m in zip("ABC", order)
                ],
            }
        )
    return items


def write_sheet(items: list[dict[str, object]], path: Path) -> None:
    """Write the Excel rating sheet."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    font, bold = Font(name="Ebrima", size=11), Font(name="Ebrima", size=11, bold=True)
    header_font = Font(name="Ebrima", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor="1F4E78")
    input_fill = PatternFill("solid", fgColor="FFF9DB")
    thin, thick = Side(style="thin", color="BFBFBF"), Side(style="medium", color="1F4E78")
    wrap = Alignment(wrap_text=True, vertical="top")
    center = Alignment(horizontal="center", vertical="top", wrap_text=True)

    book = Workbook()
    guide = book.active
    guide.title = "Instructions"
    sheet = book.create_sheet(RATING_SHEET)

    # "Ratings" tab: one row per summary, with the article shown once beside its summaries.
    for column, (title, width) in enumerate(zip(HEADERS, (6, 86, 8, 52, 16, 12, 30)), start=1):
        cell = sheet.cell(1, column, title)
        cell.font, cell.fill, cell.alignment = header_font, header_fill, center
        sheet.column_dimensions[cell.column_letter].width = width
    sheet.row_dimensions[1].height = 24
    row = 2
    for item in items:
        first, last = row, row + len(item["summaries"]) - 1
        sheet.cell(first, 1, item["number"])
        sheet.cell(first, 2, item["text"])
        # Rows of one article share its height. Excel allows at most 409 points per row.
        # Estimate the text height from the number of characters that fit on one line.
        lines = sum(len(part) // 58 + 1 for part in item["text"].split("\n")) + 1
        for summary in item["summaries"]:
            sheet.cell(row, 3, summary["code"])
            sheet.cell(row, 4, summary["text"])
            height = max(lines * 18 / len(item["summaries"]), (len(summary["text"]) // 38 + 2) * 18)
            sheet.row_dimensions[row].height = min(height, 409)
            for column in range(1, len(HEADERS) + 1):
                cell = sheet.cell(row, column)
                cell.font = bold if column in (1, 3) else font
                cell.alignment = center if column in (1, 3, 5, 6) else wrap
                cell.border = Border(
                    left=thin, right=thin, bottom=thin, top=thick if row == first else thin
                )
                if column >= 5:
                    cell.fill = input_fill
            row += 1
        sheet.merge_cells(start_row=first, end_row=last, start_column=1, end_column=1)
        sheet.merge_cells(start_row=first, end_row=last, start_column=2, end_column=2)
    end = row - 1
    # Dropdown lists keep the answers consistent and easy to count.
    for column, choices in (("E", FACTS), ("F", QUALITY)):
        rule = DataValidation(
            type="list", formula1='"' + ",".join(choices) + '"', allow_blank=True,
            showErrorMessage=True, errorTitle="Choose from the list",
            error="Please choose: " + ", ".join(choices),
        )
        rule.add(f"{column}2:{column}{end}")
        sheet.add_data_validation(rule)
    sheet.freeze_panes = "A2"

    # "Instructions" tab. The third value in each row selects its formatting.
    ratings = f"{RATING_SHEET}!$E$2:$E${end}", f"{RATING_SHEET}!$F$2:$F${end}"
    rows = [
        ("Rating Amharic news summaries", "", "title"),
        ("What to do", f"Open the '{RATING_SHEET}' tab. Read each article, then rate its 3 summaries (A, B, C). "
         "Fill in only the yellow cells.", ""),
        ("Please note", "The summaries are in random order and you are not told who wrote them. "
         "Judge only what you read, and do not open the key file before you finish.", ""),
        ("Facts", "Compare the summary with the article only, not with what you know.", "head"),
        ("True", "Everything in the summary agrees with the article.", ""),
        ("False", "At least one thing goes against the article: a wrong person, place, number or event.", ""),
        ("Not in article", "Nothing goes against the article, but something in the summary is not written there.", ""),
        ("Quality", "How good is it as a summary?", "head"),
        ("Good", "It gives the main news and is easy to read.", ""),
        ("OK", "It gives part of the main news, or is a little hard to read.", ""),
        ("Bad", "It misses the main news, or is hard to understand.", ""),
        ("Example", "Article: ኬንያ ውስጥ በጎርፍ 10 ሰዎች ሞቱ።   Summary: ኬንያ ውስጥ በጎርፍ 20 ሰዎች ሞቱ።", "head"),
        ("Rating", "Facts = False, Quality = OK, Comment = the number is wrong", ""),
        ("Progress", "", "head"),
        ("Facts rated", f"=COUNTA({ratings[0]})", "count"),
        ("Quality rated", f"=COUNTA({ratings[1]})", "count"),
        ("Total to rate", f"=ROWS({ratings[0]})", "count"),
    ]
    guide.column_dimensions["A"].width, guide.column_dimensions["B"].width = 34, 100
    for index, (label, text, style) in enumerate(rows, start=1):
        a, b = guide.cell(index, 1, label), guide.cell(index, 2, text or None)
        a.font, b.font, a.alignment, b.alignment = bold, font, wrap, wrap
        if style == "title":
            a.font, a.alignment = Font(name="Ebrima", size=16, bold=True), Alignment(vertical="center")
            guide.row_dimensions[index].height = 30
        elif style == "head":
            a.fill = b.fill = PatternFill("solid", fgColor="DDEBF7")
        elif style == "count":
            b.number_format, b.alignment = "0", Alignment(horizontal="left")
        if len(text) > 95:
            guide.row_dimensions[index].height = 36
    for page in (guide, sheet):
        page.sheet_view.showGridLines = False
        page.page_setup.orientation = "landscape"
        page.page_setup.fitToWidth, page.page_setup.fitToHeight = 1, 0
        page.sheet_properties.pageSetUpPr.fitToPage = True

    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)


def read_ratings(path: Path) -> dict[str, tuple[str | None, str | None]]:
    """Return {code: (facts, quality)}, with None where a rating is missing."""
    from openpyxl import load_workbook

    sheet = load_workbook(path, read_only=True)[RATING_SHEET]
    ratings = {}
    for row in sheet.iter_rows(min_row=2, min_col=3, max_col=6, values_only=True):
        if row[0] is None:
            continue
        values = []
        for value, choices in ((row[2], FACTS), (row[3], QUALITY)):
            # Excel turns a typed "True" into a yes/no value; str() turns it back.
            text = "" if value is None else str(value).strip()
            match = [c for c in choices if c.lower() == text.lower()]
            if text and not match:
                raise ValueError(f"Summary {row[0]}: '{text}' is not one of {', '.join(choices)}")
            values.append(match[0] if match else None)
        ratings[str(row[0])] = tuple(values)
    return ratings


def score_ratings(ratings: dict, key: dict[str, str]) -> dict[str, dict[str, object]]:
    """Percentage of each answer for every method, with 95% intervals."""
    # Protects against scoring a sheet with the key of a different sheet.
    if set(ratings) != set(key):
        raise ValueError("The codes in the sheet and in the key file do not match.")
    results = {}
    for method in METHODS:
        rows = [ratings[code] for code, name in key.items() if name == method]
        results[method] = {"total": len(rows)}
        for index, (question, choices) in enumerate((("facts", FACTS), ("quality", QUALITY))):
            # Skip empty cells, so a partly filled sheet can also be scored.
            answers = [row[index] for row in rows if row[index]]
            results[method][question] = {"rated": len(answers)}
            if answers:
                results[method][question] |= {
                    choice: {
                        "percent": round(100 * answers.count(choice) / len(answers), 1),
                        "interval": [
                            round(x, 1)
                            for x in confidence_interval(np.array([100.0 * (a == choice) for a in answers]))
                        ],
                    }
                    for choice in choices
                }
    return results


def make(sheet: Path, num_articles: int, seed: int) -> None:
    """Create the rating sheet and its key file, without overwriting an existing sheet."""
    if sheet.exists():
        raise SystemExit(f"{sheet} already exists and may contain ratings. Move it or use --sheet.")
    items = pick_items(num_articles, seed)
    write_sheet(items, sheet)
    key = {
        "seed": seed,
        "articles": {str(item["number"]): item["id"] for item in items},
        "methods": {s["code"]: s["method"] for item in items for s in item["summaries"]},
    }
    key_path(sheet).write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8")
    print(f"Saved {len(items)} articles ({len(key['methods'])} summaries) to {sheet}")


def score(sheet: Path, output: Path) -> None:
    """Count the ratings, print a table per question, and save the results."""
    key = json.loads(key_path(sheet).read_text(encoding="utf-8"))["methods"]
    results = score_ratings(read_ratings(sheet), key)
    for question, choices in (("facts", FACTS), ("quality", QUALITY)):
        print(f"\n{question.capitalize():16}{'rated':>8}" + "".join(f"{c:>26}" for c in choices))
        for method in METHODS:
            answers = results[method][question]
            line = f"{method:16}{answers['rated']:>5}/{results[method]['total']}"
            for choice in choices:
                if choice in answers:
                    low, high = answers[choice]["interval"]
                    line += f"{answers[choice]['percent']:>10.1f}% [{low:.0f}, {high:.0f}]".rjust(26)
                else:
                    line += f"{'-':>26}"
            print(line)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or score the human rating sheet.")
    parser.add_argument("action", choices=("make", "score"))
    parser.add_argument("--sheet", type=Path, default=DEFAULT_SHEET)
    parser.add_argument("--articles", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.action == "make":
        make(args.sheet, args.articles, args.seed)
    else:
        score(args.sheet, args.output)


if __name__ == "__main__":
    main()
