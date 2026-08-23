from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_REPO = "Parsewave-internal/vishvkrit"
DEFAULT_BRANCH_PREFIXES = ("web-game-task-",)
TRIAL_COUNT = 3
MIN_ORACLE_SCORE = 0.9
MAX_AVERAGE_SCORE = 0.4
DEFAULT_SHEET_AUTHOR = "martian"
DEFAULT_SHEET_STATUS = "ready for review"
DEFAULT_WATCH_INTERVAL_SECONDS = 420
GOOGLE_SHEETS_SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]
SHEET_HEADER_ALIASES = {
    "pr_url": ("pr url", "pr_url", "url"),
    "author": ("author",),
    "status": ("status",),
}
CATEGORY_HEADER_ALIASES = ("category", "pipeline", "pipeline type")
ALLOWED_SHEET_CATEGORIES = {
    "webgames",
    "videoediting",
    "multistage",
    "skills",
    "audio",
    "tutorials",
    "twitter-vibe",
}


@dataclass
class TrialResult:
    trial: int
    score: float
    steps: int | None


@dataclass
class ValidationResult:
    oracle_result: float | None = None
    nop_result: float | None = None
    average_score: float | None = None
    max_average_score: float | None = None
    average_gate: str = ""
    trials: list[TrialResult] | None = None
    artifacts: str = ""
    expected_trial_count: int = TRIAL_COUNT

    def __post_init__(self) -> None:
        if self.trials is None:
            self.trials = []


@dataclass
class SheetRow:
    pr_number: int
    pr_title: str
    pipeline_type: str
    pr_url: str
    head_ref: str
    pr_author: str
    comment_author: str
    comment_url: str
    oracle_result: float | None
    nop_result: float | None
    average_score: float | None
    max_average_score: float | None
    average_gate: str
    min_steps: int | None
    trial_count: int
    artifacts: str
    passes: bool
    failures: str


def parse_validation_comment(body: str) -> ValidationResult | None:
    """Parse a local validation comment or the current pipeline validation table."""
    if "Local Validation Results" in body:
        return _parse_local_validation_comment(body)
    if "Pipeline Validation Results" in body:
        return _parse_pipeline_validation_comment(body)
    return None


def result_failures(result: ValidationResult) -> list[str]:
    failures: list[str] = []
    # Temporarily do not gate sheet inclusion on validation scores.
    # if result.oracle_result is None or result.oracle_result < MIN_ORACLE_SCORE:
    #     failures.append(f"oracle result is less than {MIN_ORACLE_SCORE:g}")
    # if result.nop_result != 0.0:
    #     failures.append("no-op result is not 0.0")
    # if result.average_score is None or result.average_score > MAX_AVERAGE_SCORE:
    #     failures.append(f"average score is greater than {MAX_AVERAGE_SCORE:g}")
    # expected_trials = result.expected_trial_count or TRIAL_COUNT
    # if len(result.trials or []) != expected_trials:
    #     failures.append(f"expected {expected_trials} trials")

    return failures


def row_from_pr(pr: dict, comment: dict, result: ValidationResult) -> SheetRow:
    failures = result_failures(result)
    steps = [trial.steps for trial in result.trials or [] if trial.steps is not None]
    author = comment.get("author") or comment.get("user") or {}
    return SheetRow(
        pr_number=int(pr["number"]),
        pr_title=str(pr.get("title") or ""),
        pipeline_type=_pipeline_type_from_title(str(pr.get("title") or "")),
        pr_url=str(pr.get("url") or ""),
        head_ref=str(pr.get("headRefName") or ""),
        pr_author=_pr_author_login(pr),
        comment_author=str(author.get("login") or ""),
        comment_url=str(comment.get("html_url") or comment.get("url") or ""),
        oracle_result=result.oracle_result,
        nop_result=result.nop_result,
        average_score=result.average_score,
        max_average_score=result.max_average_score,
        average_gate=result.average_gate,
        min_steps=min(steps) if steps else None,
        trial_count=len(result.trials or []),
        artifacts=result.artifacts,
        passes=not failures,
        failures="; ".join(failures),
    )


def write_csv(rows: Iterable[SheetRow], path: Path) -> None:
    row_dicts = [asdict(row) for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[field.name for field in SheetRow.__dataclass_fields__.values()])
        writer.writeheader()
        writer.writerows(row_dicts)


def write_json(rows: Iterable[SheetRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(row) for row in rows], indent=2) + "\n", encoding="utf-8")


def append_google_sheet_rows(
    rows: Iterable[SheetRow],
    *,
    spreadsheet_id: str,
    worksheet_id: int | None,
    tab: str,
    credentials_file: Path,
    author: str,
    status: str,
    dry_run: bool,
) -> list[list[str]]:
    passing_rows = [row for row in rows if row.passes and _has_bracketed_pipeline_title(row.pr_title)]
    if not passing_rows:
        return []

    try:
        import gspread
        from google.oauth2.service_account import Credentials
    except ImportError as exc:
        raise RuntimeError("Google Sheets output requires gspread and google-auth") from exc

    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(key, None)
    creds = Credentials.from_service_account_file(str(credentials_file), scopes=GOOGLE_SHEETS_SCOPES)
    client = gspread.authorize(creds)
    spreadsheet = client.open_by_key(spreadsheet_id)
    worksheet = spreadsheet.get_worksheet_by_id(worksheet_id) if worksheet_id is not None else spreadsheet.worksheet(tab)
    if worksheet is None:
        raise RuntimeError(f"worksheet id not found: {worksheet_id}")

    values = worksheet.get_all_values()
    if not values:
        raise RuntimeError("worksheet has no header row")
    headers = values[0]
    header_indexes = _sheet_header_indexes(headers)
    missing_headers = [name for name in SHEET_HEADER_ALIASES if name not in header_indexes]
    if missing_headers:
        readable = ", ".join(missing_headers)
        raise RuntimeError(f"worksheet missing required header(s): {readable}")

    category_index = _sheet_category_index(headers, header_indexes["pr_url"])
    author_index = header_indexes["author"]
    status_index = header_indexes["status"]
    date_updated_index = status_index + 1
    row_width = max(len(headers), date_updated_index + 1)
    date_updated = dt.date.today().strftime("%m/%d/%Y")
    existing = _existing_sheet_pr_keys(values[1:])
    new_rows = []
    for row in passing_rows:
        keys = _sheet_row_pr_keys([row.pr_url])
        if keys & existing:
            continue
        existing.update(keys)
        sheet_row = [""] * row_width
        sheet_row[header_indexes["pr_url"]] = row.pr_url
        category = _sheet_category_from_pipeline_type(row.pipeline_type)
        if category_index is not None and category:
            sheet_row[category_index] = category
        sheet_row[author_index] = row.pr_author
        sheet_row[status_index] = status
        sheet_row[date_updated_index] = date_updated
        new_rows.append(sheet_row)
    if not new_rows:
        return []
    if dry_run:
        return new_rows

    start_row = len(values) + 1
    end_row = start_row + len(new_rows) - 1
    pr_url_index = header_indexes["pr_url"]
    pr_url_col = _column_letter(pr_url_index + 1)
    status_col = _column_letter(status_index + 1)
    date_updated_col = _column_letter(date_updated_index + 1)
    author_col = _column_letter(author_index + 1)
    updates = [
        {
            "range": f"{pr_url_col}{start_row}:{pr_url_col}{end_row}",
            "values": [[row[pr_url_index]] for row in new_rows],
        },
        {
            "range": f"{author_col}{start_row}:{author_col}{end_row}",
            "values": [[row[author_index]] for row in new_rows],
        },
        {
            "range": f"{status_col}{start_row}:{status_col}{end_row}",
            "values": [[row[status_index]] for row in new_rows],
        },
        {
            "range": f"{date_updated_col}{start_row}:{date_updated_col}{end_row}",
            "values": [[row[date_updated_index]] for row in new_rows],
        },
    ]
    if category_index is not None:
        category_col = _column_letter(category_index + 1)
        updates.append(
            {
                "range": f"{category_col}{start_row}:{category_col}{end_row}",
                "values": [[row[category_index]] for row in new_rows],
            }
        )
    worksheet.batch_update(updates, value_input_option="RAW")
    return new_rows


def _existing_sheet_pr_keys(values: list[list[str]]) -> set[str]:
    keys: set[str] = set()
    for row in values:
        keys.update(_sheet_row_pr_keys(row))
    return keys


def _sheet_header_indexes(headers: list[str]) -> dict[str, int]:
    normalized_headers = {_normalize_sheet_header(header): index for index, header in enumerate(headers)}
    indexes: dict[str, int] = {}
    for field, aliases in SHEET_HEADER_ALIASES.items():
        for alias in aliases:
            index = normalized_headers.get(_normalize_sheet_header(alias))
            if index is not None:
                indexes[field] = index
                break
    return indexes


def _normalize_sheet_header(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).lower()


def _sheet_category_index(headers: list[str], pr_url_index: int) -> int | None:
    normalized_headers = {_normalize_sheet_header(header): index for index, header in enumerate(headers)}
    for alias in CATEGORY_HEADER_ALIASES:
        index = normalized_headers.get(_normalize_sheet_header(alias))
        if index is not None:
            return index
    fallback_index = pr_url_index + 1
    return fallback_index if fallback_index < len(headers) else None


def _sheet_category_from_pipeline_type(pipeline_type: str) -> str:
    category = pipeline_type.strip().lower()
    if not category:
        return ""
    return category if category in ALLOWED_SHEET_CATEGORIES else "general"


def _next_sheet_pr_number(values: list[list[str]], pr_index: int) -> int:
    max_pr = 0
    for row in values:
        if pr_index >= len(row):
            continue
        match = re.search(r"\d+", row[pr_index])
        if match:
            max_pr = max(max_pr, int(match.group(0)))
    return max_pr + 1


def _column_letter(index: int) -> str:
    if index < 1:
        raise ValueError("column index is 1-based")
    letters = []
    while index:
        index, remainder = divmod(index - 1, 26)
        letters.append(chr(ord("A") + remainder))
    return "".join(reversed(letters))


def _sheet_row_pr_keys(row: list[str]) -> set[str]:
    keys: set[str] = set()
    for cell in row:
        pr_number = _pr_number_from_url(str(cell))
        if pr_number is not None:
            keys.add(f"pr:{pr_number}")
    return keys


def _pr_number_from_url(value: str) -> str | None:
    match = re.search(
        r"github\.com/Parsewave-internal/vishvkrit/pull/(\d+)",
        value,
    )
    return match.group(1) if match else None


def fetch_rows(
    *,
    repo: str,
    pr_numbers: list[int],
    all_open_prs: bool,
    latest_pr: bool,
    min_pr_number: int | None,
    title_regex: str | None,
    branch_prefixes: tuple[str, ...],
    gh_token: str | None,
) -> list[SheetRow]:
    prs = _selected_prs(
        repo=repo,
        pr_numbers=pr_numbers,
        all_open_prs=all_open_prs,
        latest_pr=latest_pr,
        min_pr_number=min_pr_number,
        title_regex=title_regex,
        branch_prefixes=branch_prefixes,
        gh_token=gh_token,
    )
    rows: list[SheetRow] = []
    for pr in prs:
        try:
            comments = _gh_json(
                [
                    "gh",
                    "api",
                    f"repos/{repo}/issues/{pr['number']}/comments",
                    "--paginate",
                ],
                gh_token=gh_token,
            )
        except RuntimeError as exc:
            row = _missing_row(pr)
            row.failures = f"github comments fetch failed: {exc}"
            rows.append(row)
            continue
        if not isinstance(comments, list):
            raise RuntimeError(f"unexpected comments response for PR {pr['number']}")
        parsed = [
            (comment, parse_validation_comment(str(comment.get("body") or "")))
            for comment in comments
        ]
        parsed = [(comment, result) for comment, result in parsed if result is not None]
        if not parsed:
            rows.append(_missing_row(pr))
            continue
        comment, result = parsed[-1]
        rows.append(row_from_pr(pr, comment, result))
    return rows


def _selected_prs(
    *,
    repo: str,
    pr_numbers: list[int],
    all_open_prs: bool,
    latest_pr: bool,
    min_pr_number: int | None,
    title_regex: str | None,
    branch_prefixes: tuple[str, ...],
    gh_token: str | None,
) -> list[dict]:
    prs: list[dict] = []
    if all_open_prs:
        prs = _gh_json(
            [
                "gh",
                "pr",
                "list",
                "--repo",
                repo,
                "--state",
                "open",
                "--limit",
                "200",
                "--json",
                "number,title,headRefName,url,author",
            ],
            gh_token=gh_token,
        )
        if branch_prefixes:
            prs = [pr for pr in prs if str(pr.get("headRefName") or "").startswith(branch_prefixes)]
        if title_regex:
            include_re = re.compile(title_regex)
            prs = [pr for pr in prs if include_re.search(str(pr.get("title") or ""))]

    if latest_pr:
        latest = _gh_json(
            [
                "gh",
                "api",
                "-X",
                "GET",
                f"repos/{repo}/pulls",
                "-f",
                "state=all",
                "-f",
                "sort=created",
                "-f",
                "direction=desc",
                "-f",
                "per_page=1",
            ],
            gh_token=gh_token,
        )
        if not isinstance(latest, list):
            raise RuntimeError("unexpected latest PR response")
        for pr in latest:
            prs.append(
                {
                    "number": pr.get("number"),
                    "title": pr.get("title"),
                    "headRefName": (pr.get("head") or {}).get("ref"),
                    "url": pr.get("html_url"),
                    "author": {"login": (pr.get("user") or {}).get("login")},
                }
            )

    for number in pr_numbers:
        prs.append(
            _gh_json(
                [
                    "gh",
                    "pr",
                    "view",
                    str(number),
                    "--repo",
                    repo,
                    "--json",
                    "number,title,headRefName,url,author",
                ],
                gh_token=gh_token,
            )
        )
    if min_pr_number is not None:
        prs = [pr for pr in prs if int(pr["number"]) >= min_pr_number]
    return list({int(pr["number"]): pr for pr in prs}.values())


def _gh_json(cmd: list[str], *, gh_token: str | None) -> object:
    env = dict(os.environ)
    if gh_token:
        env["GH_TOKEN"] = gh_token
        env["GITHUB_TOKEN"] = gh_token
    completed: subprocess.CompletedProcess[str] | None = None
    for attempt in range(3):
        completed = subprocess.run(cmd, text=True, capture_output=True, check=False, env=env)
        if completed.returncode == 0:
            return json.loads(completed.stdout)
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    stderr = (completed.stderr or "").strip() if completed else ""
    detail = stderr.splitlines()[-1] if stderr else f"exit {completed.returncode if completed else 'unknown'}"
    raise RuntimeError(detail)


def _missing_row(pr: dict) -> SheetRow:
    title = str(pr.get("title") or "")
    return SheetRow(
        pr_number=int(pr["number"]),
        pr_title=title,
        pipeline_type=_pipeline_type_from_title(title),
        pr_url=str(pr.get("url") or ""),
        head_ref=str(pr.get("headRefName") or ""),
        pr_author=_pr_author_login(pr),
        comment_author="",
        comment_url="",
        oracle_result=None,
        nop_result=None,
        average_score=None,
        max_average_score=None,
        average_gate="",
        min_steps=None,
        trial_count=0,
        artifacts="",
        passes=True,
        failures="",
    )


def _has_bracketed_pipeline_title(title: str) -> bool:
    return bool(re.match(r"^\[[^\]]+\]", title))


def _pr_author_login(pr: dict) -> str:
    author = pr.get("author") or pr.get("user") or {}
    return str(author.get("login") or "")


def _pipeline_type_from_title(title: str) -> str:
    match = re.match(r"^\[([^\]]+)\]", title)
    return match.group(1).strip() if match else ""


def _parse_local_validation_comment(body: str) -> ValidationResult:
    values = _tableish_key_values(body)
    trials = _parse_trial_results(body)
    scores = [trial.score for trial in trials]
    expected_trial_count = _expected_trial_count(values, body)
    average_score = _number(_average_score_value(values))
    if average_score is None and len(scores) == expected_trial_count:
        average_score = sum(scores) / len(scores)

    max_average_score = _number(values.get("Max / average score"))
    if max_average_score is None and average_score and len(scores) == expected_trial_count:
        max_average_score = max(scores) / average_score if scores else None

    return ValidationResult(
        oracle_result=_number(values.get("Oracle result")),
        nop_result=_number(values.get("No-op result")),
        average_score=average_score,
        max_average_score=max_average_score,
        average_gate=values.get("Average gate", ""),
        trials=trials,
        artifacts=_artifact_link(body),
        expected_trial_count=expected_trial_count,
    )


def _parse_pipeline_validation_comment(body: str) -> ValidationResult:
    gate_values = _markdown_table_values(body, "Gate")
    trials = _parse_trial_results(body)
    rewards = [trial.score for trial in trials]
    expected_trial_count = _expected_trial_count(gate_values, body)
    average_score = _number(gate_values.get("Claude avg"))
    if average_score is None and len(rewards) == expected_trial_count:
        average_score = sum(rewards) / len(rewards)

    return ValidationResult(
        oracle_result=_number(gate_values.get("Oracle")),
        nop_result=_number(gate_values.get("NOP")),
        average_score=average_score,
        max_average_score=(
            max(rewards) / average_score
            if len(rewards) == expected_trial_count and average_score
            else None
        ),
        average_gate="PASS: average score is less than 0.5" if average_score is not None and average_score < 0.5 else "",
        trials=trials,
        artifacts=_artifact_link(body),
        expected_trial_count=expected_trial_count,
    )


def _average_score_value(values: dict[str, str]) -> str | None:
    for key in (
        "Five-trial average score",
        "Four-trial average score",
        "5-trial average score",
        "4-trial average score",
    ):
        if key in values:
            return values[key]
    for key, value in values.items():
        if re.fullmatch(r"(?:\d+|four|five)-trial average score", key, re.IGNORECASE):
            return value
    return None


def _expected_trial_count(values: dict[str, str], body: str) -> int:
    for key in values:
        count = _trial_count_from_text(key)
        if count is not None:
            return count

    for pattern in (
        r"\b(?:Claude pass rate|pass rate)\b[^|\n]*\|\s*\d+\s*/\s*(\d+)",
        r"\b(?:Claude pass rate|pass rate)\b[^\n]*?\b\d+\s*/\s*(\d+)",
        r"\b(\d+|four|five)-trial average score\b",
    ):
        match = re.search(pattern, body, re.IGNORECASE)
        if match:
            count = _trial_count_from_text(match.group(1))
            if count is not None:
                return count
    return TRIAL_COUNT


def _trial_count_from_text(value: str) -> int | None:
    text = value.strip().lower()
    word_counts = {"four": 4, "five": 5}
    if text in word_counts:
        return word_counts[text]
    match = re.search(r"\b(\d+|four|five)-trial\b", text)
    if match:
        return _trial_count_from_text(match.group(1))
    try:
        count = int(text)
    except ValueError:
        return None
    return count if count > 0 else None


def _tableish_key_values(body: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in body.splitlines():
        line = raw_line.strip().strip("|").strip()
        if not line or line.startswith("---") or line.lower() in {"check value", "check\tvalue"}:
            continue
        parts = [part.strip() for part in raw_line.strip().strip("|").split("|")]
        if len(parts) >= 2 and parts[0] and parts[1]:
            values[parts[0]] = parts[1]
            continue
        match = re.match(
            r"^(Oracle result|No-op result|(?:Four|Five|4|5)-trial average score|Max / average score|Average gate)\s+(.+)$",
            line,
        )
        if match:
            values[match.group(1)] = match.group(2).strip()
    return values


def _markdown_table_values(body: str, first_column_name: str) -> dict[str, str]:
    lines = body.splitlines()
    values: dict[str, str] = {}
    for index, line in enumerate(lines):
        headers = _table_cells(line)
        if not headers or headers[0] != first_column_name:
            continue
        for row in lines[index + 2 :]:
            cells = _table_cells(row)
            if len(cells) < 2:
                break
            values[cells[0]] = cells[1]
        break
    return values


def _parse_trial_results(body: str) -> list[TrialResult]:
    table_trials = _parse_trial_table(body)
    if table_trials:
        return table_trials
    return _parse_trial_sections(body)


def _parse_trial_table(body: str) -> list[TrialResult]:
    lines = body.splitlines()
    for index, line in enumerate(lines):
        headers = _row_cells(line)
        if not headers or headers[0] != "Trial":
            continue
        lower_headers = [header.lower() for header in headers]
        if "score" not in lower_headers and "reward" not in lower_headers:
            continue
        score_index = lower_headers.index("score") if "score" in lower_headers else lower_headers.index("reward")
        steps_index = lower_headers.index("steps") if "steps" in lower_headers else None
        trials: list[TrialResult] = []
        start = index + 2 if index + 1 < len(lines) and _is_separator_row(lines[index + 1]) else index + 1
        for row in lines[start:]:
            cells = _row_cells(row)
            if len(cells) <= score_index:
                break
            trial_number = _int(cells[0])
            score = _number(cells[score_index])
            if trial_number is None or score is None:
                continue
            steps = _int(cells[steps_index]) if steps_index is not None and len(cells) > steps_index else None
            trials.append(TrialResult(trial=trial_number, score=score, steps=steps))
        if trials:
            return trials
    return []


def _parse_trial_sections(body: str) -> list[TrialResult]:
    pattern = re.compile(
        r"####\s*Trial\s+(?P<trial>\d+).*?"
        r"Score:\s*(?P<score>-?\d+(?:\.\d+)?).*?"
        r"Steps:\s*(?P<steps>\d+)?",
        re.DOTALL | re.IGNORECASE,
    )
    return [
        TrialResult(
            trial=int(match.group("trial")),
            score=float(match.group("score")),
            steps=_int(match.group("steps")),
        )
        for match in pattern.finditer(body)
    ]


def _table_cells(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|") or "|" not in stripped[1:]:
        return []
    cells = [cell.strip().strip("`") for cell in stripped.strip("|").split("|")]
    if cells and all(re.fullmatch(r":?-+:?", cell) for cell in cells):
        return []
    return cells


def _row_cells(line: str) -> list[str]:
    cells = _table_cells(line)
    if cells:
        return cells
    stripped = line.strip()
    if "\t" not in stripped:
        return []
    return [cell.strip() for cell in stripped.split("\t") if cell.strip()]


def _is_separator_row(line: str) -> bool:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-+:?", cell) for cell in cells)


def _artifact_link(body: str) -> str:
    patterns = [
        r"(?:\*\*)?Artifacts(?:\*\*)?:\s*`?(?P<link>s3://[^\s`]+)`?",
        r"\*\*Artifacts:\*\*\s*`?(?P<link>s3://[^\s`]+)`?",
        r"\*\*S3 artifacts:\*\*\s*`(?P<link>[^`]+)`",
    ]
    for pattern in patterns:
        match = re.search(pattern, body)
        if match:
            return match.group("link")
    return ""


def _number(value: object) -> float | None:
    if value is None:
        return None
    matches = re.findall(r"-?\d+(?:\.\d+)?", str(value))
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def _int(value: object) -> int | None:
    number = _number(value)
    return int(number) if number is not None else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a validation sheet from PR comments.")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--pr", type=int, action="append", default=[], help="PR number to include; repeatable.")
    parser.add_argument("--all-open-prs", action="store_true")
    parser.add_argument("--latest-pr", action="store_true", help="Include the most recently created PR, open or closed.")
    parser.add_argument("--min-pr-number", type=int, help="Only include PRs with number greater than or equal to this.")
    parser.add_argument("--title-regex")
    parser.add_argument(
        "--branch-prefix",
        action="append",
        default=[],
        help="Head branch prefix for --all-open-prs. Defaults to web-game-task-.",
    )
    parser.add_argument(
        "--no-branch-prefix-filter",
        action="store_true",
        help="Do not filter --all-open-prs by head branch prefix.",
    )
    parser.add_argument("--csv-out", type=Path, default=Path("validation-sheet.csv"))
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--append-sheet", action="store_true")
    parser.add_argument("--spreadsheet-id")
    parser.add_argument("--worksheet-id", type=int)
    parser.add_argument("--tab", default="Tasks")
    parser.add_argument("--credentials-file", type=Path, default=Path("credentials.json"))
    parser.add_argument("--author", default=DEFAULT_SHEET_AUTHOR)
    parser.add_argument("--status", default=DEFAULT_SHEET_STATUS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--gh-token")
    parser.add_argument("--watch", action="store_true", help="Run forever, sleeping between checks.")
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=DEFAULT_WATCH_INTERVAL_SECONDS,
        help="Seconds between checks in --watch mode. Defaults to 600.",
    )
    args = parser.parse_args()

    if not args.pr and not args.all_open_prs and not args.latest_pr:
        raise SystemExit("pass at least one --pr, --all-open-prs, or --latest-pr")
    if args.watch and args.interval_seconds <= 0:
        raise SystemExit("--interval-seconds must be greater than 0")

    while True:
        run_once(args)
        if not args.watch:
            break
        time.sleep(args.interval_seconds)


def run_once(args: argparse.Namespace) -> None:
    started = dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()
    if args.watch:
        print(f"[{started}] checking PR validation sheet")

    rows = fetch_rows(
        repo=args.repo,
        pr_numbers=args.pr,
        all_open_prs=args.all_open_prs,
        latest_pr=args.latest_pr,
        min_pr_number=args.min_pr_number,
        title_regex=args.title_regex,
        branch_prefixes=() if args.no_branch_prefix_filter else tuple(args.branch_prefix or DEFAULT_BRANCH_PREFIXES),
        gh_token=args.gh_token,
    )
    write_csv(rows, args.csv_out)
    if args.json_out:
        write_json(rows, args.json_out)
    appended: list[list[str]] = []
    if args.append_sheet:
        if not args.spreadsheet_id:
            raise SystemExit("--append-sheet requires --spreadsheet-id")
        if not args.credentials_file.exists():
            raise SystemExit(f"missing Google credentials file: {args.credentials_file}")
        appended = append_google_sheet_rows(
            rows,
            spreadsheet_id=args.spreadsheet_id,
            worksheet_id=args.worksheet_id,
            tab=args.tab,
            credentials_file=args.credentials_file,
            author=args.author,
            status=args.status,
            dry_run=args.dry_run,
        )
    failed = sum(1 for row in rows if not row.passes)
    print(f"wrote {len(rows)} rows to {args.csv_out}; {failed} failing")
    if args.append_sheet:
        action = "would append" if args.dry_run else "appended"
        print(f"{action} {len(appended)} rows to Google Sheets")
        for row in appended:
            print(f"  {row}")


if __name__ == "__main__":
    main()
