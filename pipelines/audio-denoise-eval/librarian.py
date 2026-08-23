"""Librarian ownership and recovery for immutable audio candidates."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml
from engine_launcher import register_step
from engine_launcher.engine.context import StepResult


DEFAULT_BASE_URL = "https://alexandria.parsewave.ai"
DEFAULT_COLLECTION = "speech-denoising-stems"
PREFIX_ENV = "OVO_SOUND_CANDIDATE_PREFIX"
EXACT_PREFIX_ENV = "LIBRARIAN_ASSET_PREFIX"
FINAL_STATES = {"returned", "stolen"}
BUILDER_REPAIRABLE_FREEZE_MARKERS = (
    "rubric",
    "instruction",
    "task.toml",
    "[task].",
    "[metadata]",
    "metadata.",
    "source_url",
    "source_revision",
    "derived_files",
    "verifier settings",
    "agent timeout",
    "environment settings",
    "solution settings",
)
BUILDER_NONREPAIRABLE_FREEZE_MARKERS = (
    "builder changed protected files",
    "protected task file",
    "candidate staging",
    "candidate contract",
    "credential-shaped",
    "librarian",
    "symlink is forbidden",
    "trusted task payload",
    "trusted verifier",
    "verifier-template.json",
)
_ACTIVE_LOANS: dict[tuple[str, str], "Asset"] = {}
_RUNTIME_API_KEY = (
    os.environ.pop("LIBRARIAN_API_KEY", "").strip()
    or os.environ.pop("LIBRARIAN", "").strip()
    or None
)


class LibrarianError(RuntimeError):
    pass


class AmbiguousMutation(LibrarianError):
    pass


class AmbiguousReturn(LibrarianError):
    pass


@dataclass(frozen=True)
class Asset:
    status: str
    asset_id: str
    asset_name: str
    asset_prefix: str
    collection: str
    subcollection_prefix: str
    return_count: int = 0
    task_url: str | None = None

    @classmethod
    def from_payload(cls, payload: object) -> "Asset":
        if not isinstance(payload, Mapping):
            raise LibrarianError("Librarian response must be a JSON object")
        required: dict[str, str] = {}
        for key in (
            "status",
            "asset_id",
            "asset_name",
            "asset_prefix",
            "collection",
            "subcollection_prefix",
        ):
            value = payload.get(key)
            if not isinstance(value, str) or not value.strip():
                raise LibrarianError(f"Librarian response has invalid {key!r}")
            required[key] = value.strip()
        if required["status"] not in {"available", "loaned", "blocked", "stolen"}:
            raise LibrarianError("Librarian response has an unknown status")
        try:
            uuid.UUID(required["asset_id"])
        except ValueError as exc:
            raise LibrarianError("Librarian response has an invalid asset_id") from exc
        if not required["asset_prefix"].startswith("s3://") or not required[
            "asset_prefix"
        ].endswith("/"):
            raise LibrarianError("Librarian response has an invalid asset_prefix")
        return_count = payload.get("return_count", 0)
        if isinstance(return_count, bool) or not isinstance(return_count, int):
            raise LibrarianError("Librarian response has an invalid return_count")
        task_url = payload.get("task_url")
        if task_url is not None and not isinstance(task_url, str):
            raise LibrarianError("Librarian response has an invalid task_url")
        return cls(**required, return_count=return_count, task_url=task_url)


class LibrarianClient:
    def __init__(self, base_url: str, api_key: str, *, timeout_sec: float = 30) -> None:
        if not api_key:
            raise ValueError("Librarian API key is required")
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.timeout_sec = timeout_sec

    def loan(self, collection: str, asset_prefix: str | None = None) -> Asset:
        payload: dict[str, str] = {"collection": collection}
        if asset_prefix:
            payload["asset_prefix"] = asset_prefix
        result = self._action("loan", payload, mutation=True)
        if result.status != "loaned" or result.collection != collection:
            raise AmbiguousMutation("Librarian loan outcome is ambiguous")
        if asset_prefix and result.asset_prefix != asset_prefix:
            raise AmbiguousMutation("Librarian loan returned a different asset")
        return result

    def status(self, asset_prefix: str) -> Asset:
        result = self._action("status", {"asset_prefix": asset_prefix})
        if result.asset_prefix != asset_prefix:
            raise LibrarianError("Librarian status returned a different asset")
        return result

    def return_asset(self, asset_prefix: str) -> Asset:
        result = self._action(
            "return", {"asset_prefix": asset_prefix}, mutation=True
        )
        if result.status != "available" or result.asset_prefix != asset_prefix:
            raise AmbiguousMutation("Librarian return outcome is ambiguous")
        return result

    def steal(self, asset_prefix: str) -> Asset:
        result = self._action("steal", {"asset_prefix": asset_prefix}, mutation=True)
        if result.status != "stolen" or result.asset_prefix != asset_prefix:
            raise AmbiguousMutation("Librarian steal outcome is ambiguous")
        return result

    def block(self, asset_prefix: str, reason: str | None = None) -> Asset:
        payload = {"asset_prefix": asset_prefix}
        if reason:
            payload["reason"] = reason
        result = self._action("block", payload, mutation=True)
        if result.status != "blocked":
            raise AmbiguousMutation("Librarian block outcome is ambiguous")
        return result

    def unblock(self, asset_prefix: str) -> Asset:
        result = self._action(
            "unblock", {"asset_prefix": asset_prefix}, mutation=True
        )
        if result.status != "available":
            raise AmbiguousMutation("Librarian unblock outcome is ambiguous")
        return result

    def restore(self, asset_prefix: str) -> Asset:
        result = self._action(
            "restore", {"asset_prefix": asset_prefix}, mutation=True
        )
        if result.status != "available":
            raise AmbiguousMutation("Librarian restore outcome is ambiguous")
        return result

    def link_task(self, asset_prefix: str, task_url: str) -> Asset:
        result = self._action(
            "link-task",
            {"asset_prefix": asset_prefix, "task_url": task_url},
            mutation=True,
        )
        if result.asset_prefix != asset_prefix or result.status not in {
            "loaned",
            "stolen",
        }:
            raise AmbiguousMutation("Librarian task-link outcome is ambiguous")
        return result

    def donate(self, collection: str, asset_prefix: str) -> Asset:
        result = self._action(
            "donate",
            {"collection": collection, "asset_prefix": asset_prefix},
            mutation=True,
        )
        if result.asset_prefix != asset_prefix or result.status != "available":
            raise AmbiguousMutation("Librarian donation outcome is ambiguous")
        return result

    def _action(
        self, action: str, payload: Mapping[str, str], *, mutation: bool = False
    ) -> Asset:
        request = urllib.request.Request(
            f"{self.base_url}/{action}",
            data=json.dumps(dict(payload)).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            if mutation and exc.code >= 500:
                raise AmbiguousMutation(
                    f"Librarian /{action} returned HTTP {exc.code}"
                ) from exc
            raise LibrarianError(
                f"Librarian /{action} returned HTTP {exc.code}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if mutation:
                raise AmbiguousMutation(
                    f"Librarian /{action} failed with {type(exc).__name__}"
                ) from exc
            raise LibrarianError(
                f"Librarian /{action} failed with {type(exc).__name__}"
            ) from exc
        try:
            payload_value = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            error = f"Librarian /{action} returned non-JSON data"
            if mutation:
                raise AmbiguousMutation(error) from exc
            raise LibrarianError(error) from exc
        try:
            return Asset.from_payload(payload_value)
        except LibrarianError as exc:
            if mutation:
                raise AmbiguousMutation(
                    f"Librarian /{action} returned invalid data"
                ) from exc
            raise


class JournalStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def start_intent(
        self, ctx: Any, collection: str, asset_prefix: str | None
    ) -> Path:
        path = self.root / f"loan-{uuid.uuid4()}.json"
        self.write(
            path,
            {
                "run_id": str(ctx.run_id),
                "task_id": str(ctx.task_id),
                "owner_pid": os.getpid(),
                "owner_start": process_start(os.getpid()),
                "requested_collection": collection,
                "requested_asset_prefix": asset_prefix,
                "state": "borrowing",
            },
        )
        return path

    def attach(self, path: Path, asset: Asset) -> None:
        value = self.read(path)
        value.update(asdict(asset))
        value["state"] = "building"
        self.write(path, value)

    def update(self, path: Path, state: str, **updates: Any) -> None:
        value = self.read(path)
        value.update(updates)
        value["state"] = state
        self.write(path, value)

    def read(self, path: Path) -> dict[str, Any]:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LibrarianError(f"loan journal is unreadable: {path.name}") from exc
        if not isinstance(value, dict):
            raise LibrarianError(f"loan journal is invalid: {path.name}")
        return value

    def records(self) -> Iterator[tuple[Path, dict[str, Any]]]:
        if not self.root.is_dir():
            return
        for path in sorted(self.root.glob("loan-*.json")):
            yield path, self.read(path)

    @contextlib.contextmanager
    def lock(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".reconcile.lock").open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def write(self, path: Path, value: Mapping[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", dir=self.root
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(dict(value), handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary)


class GitHubReview:
    def __init__(self, runner: Callable[..., subprocess.CompletedProcess[str]] | None = None) -> None:
        self.runner = runner or subprocess.run

    def find_branch(self, ctx: Any, repo: str, branch: str) -> str | None:
        rows = self._run(
            ctx,
            [
                "gh",
                "pr",
                "list",
                "--repo",
                repo,
                "--head",
                branch,
                "--state",
                "all",
                "--json",
                "url",
                "--limit",
                "1",
            ],
        )
        if not isinstance(rows, list) or not rows:
            return None
        url = rows[0].get("url") if isinstance(rows[0], Mapping) else None
        if not isinstance(url, str) or not url:
            raise LibrarianError("GitHub PR lookup returned no URL")
        return url

    def state(self, ctx: Any, pr_url: str) -> str:
        value = self._run(
            ctx,
            ["gh", "pr", "view", pr_url, "--json", "state"],
        )
        state = value.get("state") if isinstance(value, Mapping) else None
        normalized = str(state or "").casefold()
        if normalized not in {"open", "closed", "merged"}:
            raise LibrarianError("GitHub returned an unknown PR state")
        return normalized

    def _run(self, ctx: Any, command: list[str]) -> Any:
        token = str(
            getattr(getattr(ctx, "credentials", None), "github_token", "") or ""
        )
        if not token:
            raise LibrarianError("GitHub token is unavailable for loan recovery")
        environment = dict(os.environ)
        environment["GH_TOKEN"] = token
        for key in (
            "LIBRARIAN",
            "LIBRARIAN_API_KEY",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "http_proxy",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
        ):
            environment.pop(key, None)
        result = self.runner(
            command,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            raise LibrarianError("GitHub PR lookup failed")
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise LibrarianError("GitHub PR lookup returned invalid JSON") from exc


class ManagedPipeline:
    def __init__(
        self,
        *,
        client: LibrarianClient,
        journal: JournalStore,
        review: GitHubReview,
        registry: Mapping[str, Any],
        process_is_active: Callable[[int, str | None], bool] | None = None,
    ) -> None:
        self.client = client
        self.journal = journal
        self.review = review
        self.registry = registry
        self.process_is_active = process_is_active or process_is_active_default

    async def run(self, ctx: Any, params: dict[str, Any]) -> tuple[bool, str | None]:
        collection = str(params.get("collection") or DEFAULT_COLLECTION).strip()
        if not collection:
            return False, "Librarian collection must be non-empty"
        repair_attempts = params.get("builder_repair_attempts", 0)
        if (
            isinstance(repair_attempts, bool)
            or not isinstance(repair_attempts, int)
            or not 0 <= repair_attempts <= 4
        ):
            return False, "builder_repair_attempts must be an integer from 0 through 4"
        steps = params.get("steps")
        validation = self.validate_steps(steps)
        if validation:
            return False, validation
        exact_prefix = str(
            os.environ.get(EXACT_PREFIX_ENV)
            or os.environ.get(PREFIX_ENV)
            or params.get("asset_prefix")
            or ""
        ).strip() or None
        if exact_prefix and requested_task_count() != 1:
            return False, "exact Librarian asset selection requires --count 1"
        reconciliation = self.reconcile(ctx)
        if reconciliation:
            return False, reconciliation
        try:
            journal_path = self.journal.start_intent(ctx, collection, exact_prefix)
        except Exception as exc:
            return False, f"Librarian loan intent could not be journaled: {type(exc).__name__}: {exc}"
        try:
            asset = self.client.loan(collection, exact_prefix)
        except AmbiguousMutation as exc:
            self.journal.update(
                journal_path,
                "cleanup_required",
                loan_outcome_ambiguous=True,
                cleanup_error=str(exc),
            )
            return False, f"Librarian loan requires operator reconciliation: {exc}"
        except LibrarianError as exc:
            self.journal.update(journal_path, "loan_failed", cleanup_error=str(exc))
            return False, str(exc)
        try:
            self.journal.attach(journal_path, asset)
        except Exception as exc:
            cleanup = self.return_loan(journal_path, asset)
            message = f"Librarian loan could not be journaled: {type(exc).__name__}: {exc}"
            return False, f"{message}; {cleanup}" if cleanup else message
        key = active_key(ctx)
        _ACTIVE_LOANS[key] = asset
        outcome: tuple[bool, str | None] = (False, "managed pipeline did not run")
        failed_step: str | None = None
        deployment: dict[str, str] = {}
        pr_url: str | None = None
        try:
            for entry in steps:
                name = str(entry["step"])
                success, error = await self.run_step(
                    ctx, name, dict(entry.get("params") or {})
                )
                if name == "denoise.freeze_task" and not success and repair_attempts:
                    success, error = await self.repair_builder_output(
                        ctx,
                        steps,
                        error,
                        attempts=repair_attempts,
                        freeze_params=dict(entry.get("params") or {}),
                    )
                if name == "deploy.gh_push" and success:
                    result = ctx.step_results.get(name)
                    artifacts = result.artifacts if result is not None else {}
                    repo = str(artifacts.get("repo") or "")
                    branch = str(artifacts.get("branch") or "")
                    if repo and branch:
                        deployment = {"repo": repo, "branch": branch}
                        self.journal.update(
                            journal_path,
                            "pushed",
                            deployment_repo=repo,
                            deployment_branch=branch,
                        )
                if name == "deploy.open_pr" and success:
                    pr_url = self.pr_url(ctx)
                    link_error = self.link_task(journal_path, asset, pr_url)
                    if link_error:
                        return False, link_error
                if not success and entry.get("blocking", True):
                    failed_step = name
                    outcome = False, f"Step '{name}' failed: {error}"
                    break
            else:
                outcome = True, None
        except BaseException:
            disposition = self.disposition(ctx, failed_step)
            self.finish(
                ctx,
                journal_path,
                asset,
                disposition=disposition,
                pr_url=pr_url,
                deployment=deployment,
            )
            raise
        finally:
            _ACTIVE_LOANS.pop(key, None)
        disposition = self.disposition(ctx, failed_step)
        finish_error = self.finish(
            ctx,
            journal_path,
            asset,
            disposition=disposition,
            pr_url=pr_url,
            deployment=deployment,
        )
        if finish_error:
            return False, finish_error
        return outcome

    async def repair_builder_output(
        self,
        ctx: Any,
        steps: list[Mapping[str, Any]],
        error: str | None,
        *,
        attempts: int,
        freeze_params: dict[str, Any],
    ) -> tuple[bool, str | None]:
        edit_entry = next(
            (
                entry
                for entry in reversed(steps)
                if entry.get("step") == "edit.codex"
            ),
            None,
        )
        if edit_entry is None:
            return False, error
        feedback = getattr(ctx, "feedback", None)
        if not isinstance(feedback, list):
            return False, error
        original_feedback_count = len(feedback)
        current_error = error
        try:
            for attempt in range(1, attempts + 1):
                if not self.repairable_freeze_error(current_error):
                    break
                lowered_error = str(current_error).casefold()
                if "rubric fairness violation" in lowered_error or "rubric fairness semantic audit failed" in lowered_error:
                    feedback.append(
                        f"Builder repair pass {attempt} of {attempts}. "
                        "The fairness gate rejected rubric predicates that assert song-specific BPM, key, section, source-order, reprise, outro, placement, automation, effect-call, named-performer, named-source, instrument-combination, or spatial-treatment facts. "
                        "Remove each unsupported claim from the affected predicate and its reasoning. Replace performer or filename labels with generic audible roles such as featured vocals when the instruction does not name the performer. Replace unsupported instrument combinations or width/panning requirements with the broader supported musical role. Keep only requirements stated in instruction.md or directly inferable from the supplied source audio. Do not add hidden metadata to instruction.md. "
                        f"Gate details: {current_error}"
                    )
                else:
                    feedback.append(
                        f"Builder repair pass {attempt} of {attempts}. "
                        f"Fix this exact trusted validation failure: {current_error}"
                    )
                repaired, repair_error = await self.run_step(
                    ctx,
                    "edit.codex",
                    dict(edit_entry.get("params") or {}),
                )
                if not repaired:
                    return False, f"builder repair pass {attempt} failed: {repair_error}"
                frozen, current_error = await self.run_step(
                    ctx, "denoise.freeze_task", freeze_params
                )
                if frozen:
                    return True, None
            return False, current_error
        finally:
            del feedback[original_feedback_count:]

    @staticmethod
    def repairable_freeze_error(error: str | None) -> bool:
        if not isinstance(error, str):
            return False
        lowered = error.casefold()
        if "rubric fairness violation" in lowered or "rubric fairness semantic audit failed" in lowered:
            return True
        if not error.startswith("task freeze failed:"):
            return False
        if any(marker in lowered for marker in BUILDER_NONREPAIRABLE_FREEZE_MARKERS):
            return False
        return any(marker in lowered for marker in BUILDER_REPAIRABLE_FREEZE_MARKERS)

    def validate_steps(self, steps: Any) -> str | None:
        if not isinstance(steps, list) or not steps:
            return "managed Librarian steps must be a non-empty list"
        for entry in steps:
            if not isinstance(entry, Mapping) or not isinstance(entry.get("step"), str):
                return "managed Librarian entries must define a step"
            if entry["step"] not in self.registry:
                return f"unknown managed Librarian step: {entry['step']}"
            if not isinstance(entry.get("params", {}), Mapping):
                return f"managed Librarian step params must be a mapping: {entry['step']}"
            if not isinstance(entry.get("blocking", True), bool):
                return f"managed Librarian blocking must be boolean: {entry['step']}"
        return None

    async def run_step(
        self, ctx: Any, name: str, params: dict[str, Any]
    ) -> tuple[bool, str | None]:
        started = asyncio.get_running_loop().time()
        try:
            success, error = await self.registry[name](ctx, params)
        except Exception as exc:
            success, error = False, f"{type(exc).__name__}: {exc}"
        prior = ctx.step_results.get(name)
        artifacts = dict(prior.artifacts) if prior is not None else {}
        ctx.step_results[name] = StepResult(
            name=name,
            success=success,
            duration_s=asyncio.get_running_loop().time() - started,
            retry_count=int(getattr(ctx, "retry_attempt", 0) or 0),
            error=error if not success else None,
            artifacts=artifacts,
        )
        return success, error

    def disposition(self, ctx: Any, failed_step: str | None) -> str:
        if failed_step != "denoise.validate_scores":
            return "return"
        result = ctx.step_results.get(failed_step)
        artifacts = result.artifacts if result is not None else {}
        return "steal" if artifacts.get("librarian_disposition") == "steal" else "return"

    def pr_url(self, ctx: Any) -> str:
        opened = ctx.step_results.get("deploy.open_pr")
        pushed = ctx.step_results.get("deploy.gh_push")
        opened_artifacts = opened.artifacts if opened is not None else {}
        pushed_artifacts = pushed.artifacts if pushed is not None else {}
        direct = opened_artifacts.get("pr_url") or opened_artifacts.get("url")
        if isinstance(direct, str) and direct:
            return direct
        repo = str(pushed_artifacts.get("repo") or "")
        number = str(opened_artifacts.get("pr_number") or "")
        if not repo or not number:
            raise LibrarianError("deployment produced no PR identity")
        return f"https://github.com/{repo}/pull/{number}"

    def link_task(self, path: Path, asset: Asset, pr_url: str) -> str | None:
        try:
            linked = self.client.link_task(asset.asset_prefix, pr_url)
            if linked.task_url not in {None, pr_url}:
                raise LibrarianError("Librarian linked a different task URL")
            self.journal.update(path, "awaiting_review", pr_url=pr_url)
            return None
        except Exception as exc:
            self.journal.update(
                path,
                "cleanup_required",
                pr_url=pr_url,
                link_outcome_ambiguous=isinstance(exc, AmbiguousMutation),
                cleanup_error=f"{type(exc).__name__}: {exc}",
            )
            return f"Librarian task link requires operator attention: {exc}"

    def finish(
        self,
        ctx: Any,
        path: Path,
        asset: Asset,
        *,
        disposition: str,
        pr_url: str | None,
        deployment: Mapping[str, str],
    ) -> str | None:
        if pr_url:
            current = self.journal.read(path)
            if current.get("state") != "awaiting_review":
                return self.link_task(path, asset, pr_url)
            return None
        if deployment:
            try:
                discovered = self.review.find_branch(
                    ctx, deployment["repo"], deployment["branch"]
                )
            except Exception as exc:
                self.journal.update(
                    path,
                    "cleanup_required",
                    pr_state_ambiguous=True,
                    cleanup_error=f"{type(exc).__name__}: {exc}",
                )
                return "Librarian cleanup withheld because PR state is ambiguous"
            if discovered:
                return self.link_task(path, asset, discovered)
        if disposition == "steal":
            return self.steal_loan(path, asset, reason="solver_average_too_high")
        return self.return_loan(path, asset)

    def return_once(self, asset: Asset) -> None:
        current = self.client.status(asset.asset_prefix)
        if current.status == "available":
            return
        if current.status != "loaned":
            raise LibrarianError(f"cannot return asset in state {current.status!r}")
        try:
            self.client.return_asset(asset.asset_prefix)
        except AmbiguousMutation as exc:
            observed = self.client.status(asset.asset_prefix)
            if observed.status == "available":
                return
            if observed.status == "loaned":
                raise AmbiguousReturn(
                    "ambiguous return still reports loaned and was not retried"
                ) from exc
            raise LibrarianError(
                f"ambiguous return reconciled to {observed.status!r}"
            ) from exc

    def return_loan(self, path: Path, asset: Asset) -> str | None:
        try:
            self.journal.update(path, "returning", return_outcome_ambiguous=True)
            self.return_once(asset)
            self.journal.update(path, "returned", return_outcome_ambiguous=False)
            return None
        except Exception as exc:
            self.journal.update(
                path,
                "cleanup_required",
                return_outcome_ambiguous=True,
                cleanup_error=f"{type(exc).__name__}: {exc}",
            )
            return f"Librarian return requires operator attention: {exc}"

    def steal_loan(self, path: Path, asset: Asset, *, reason: str) -> str | None:
        try:
            current = self.client.status(asset.asset_prefix)
            if current.status != "stolen":
                self.journal.update(
                    path,
                    "stealing",
                    disposition_reason=reason,
                    steal_outcome_ambiguous=True,
                )
                try:
                    self.client.steal(asset.asset_prefix)
                except AmbiguousMutation as exc:
                    observed = self.client.status(asset.asset_prefix)
                    if observed.status != "stolen":
                        raise LibrarianError(
                            "ambiguous steal did not reconcile to stolen"
                        ) from exc
            self.journal.update(
                path,
                "stolen",
                disposition_reason=reason,
                steal_outcome_ambiguous=False,
            )
            return None
        except Exception as exc:
            self.journal.update(
                path,
                "cleanup_required",
                disposition_reason=reason,
                steal_outcome_ambiguous=True,
                cleanup_error=f"{type(exc).__name__}: {exc}",
            )
            return f"Librarian steal requires operator attention: {exc}"

    def reconcile(self, ctx: Any) -> str | None:
        errors: list[str] = []
        with self.journal.lock():
            for path, value in self.journal.records():
                state = str(value.get("state") or "")
                if state in FINAL_STATES or state == "loan_failed":
                    continue
                if state in {"building", "pushed"}:
                    try:
                        owner_pid = int(value.get("owner_pid") or -1)
                    except (TypeError, ValueError):
                        owner_pid = -1
                    if self.process_is_active(owner_pid, value.get("owner_start")):
                        continue
                try:
                    asset = Asset.from_payload(value)
                except LibrarianError as exc:
                    if state == "borrowing":
                        errors.append(f"{path.name}: ambiguous loan requires operator review")
                    else:
                        errors.append(f"{path.name}: {exc}")
                    continue
                try:
                    if value.get("steal_outcome_ambiguous") is True:
                        observed = self.client.status(asset.asset_prefix)
                        if observed.status == "stolen":
                            self.journal.update(
                                path, "stolen", steal_outcome_ambiguous=False
                            )
                        else:
                            errors.append(
                                f"{path.name}: ambiguous steal reports {observed.status}"
                            )
                        continue
                    if value.get("return_outcome_ambiguous") is True:
                        observed = self.client.status(asset.asset_prefix)
                        if observed.status == "available":
                            self.journal.update(
                                path, "returned", return_outcome_ambiguous=False
                            )
                        else:
                            errors.append(
                                f"{path.name}: ambiguous return reports {observed.status}"
                            )
                        continue
                    pr_url = value.get("pr_url")
                    if isinstance(pr_url, str) and pr_url:
                        review_state = self.review.state(ctx, pr_url)
                        if review_state == "open":
                            self.journal.update(path, "awaiting_review", pr_url=pr_url)
                        elif review_state == "merged":
                            error = self.steal_loan(
                                path, asset, reason="task_pr_merged"
                            )
                            if error:
                                errors.append(f"{path.name}: {error}")
                        else:
                            error = self.return_loan(path, asset)
                            if error:
                                errors.append(f"{path.name}: {error}")
                        continue
                    repo = value.get("deployment_repo")
                    branch = value.get("deployment_branch")
                    if isinstance(repo, str) and isinstance(branch, str) and repo and branch:
                        discovered = self.review.find_branch(ctx, repo, branch)
                        if discovered:
                            error = self.link_task(path, asset, discovered)
                            if error:
                                errors.append(f"{path.name}: {error}")
                            continue
                    error = self.return_loan(path, asset)
                    if error:
                        errors.append(f"{path.name}: {error}")
                except Exception as exc:
                    self.journal.update(
                        path,
                        "cleanup_required",
                        cleanup_error=f"{type(exc).__name__}: {exc}",
                    )
                    errors.append(f"{path.name}: {exc}")
        return "Librarian recovery failed: " + "; ".join(errors) if errors else None


def active_key(ctx: Any) -> tuple[str, str]:
    return str(getattr(ctx, "run_id", "")), str(getattr(ctx, "task_id", ""))


def active_loan(ctx: Any) -> Asset | None:
    key = active_key(ctx)
    if not all(key):
        return None
    return _ACTIVE_LOANS.get(key)


def process_start(pid: int) -> str | None:
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[21]
    except (OSError, IndexError):
        return None


def process_is_active_default(pid: int, expected_start: str | None) -> bool:
    if pid <= 0:
        return False
    actual = process_start(pid)
    return actual is not None and (expected_start is None or actual == expected_start)


def requested_task_count(argv: list[str] | None = None) -> int:
    values = list(sys.argv if argv is None else argv)
    for index, value in enumerate(values):
        if value == "--count" and index + 1 < len(values):
            try:
                return int(values[index + 1])
            except ValueError:
                return -1
        if value.startswith("--count="):
            try:
                return int(value.split("=", 1)[1])
            except ValueError:
                return -1
    return 1


def load_api_key(pipeline_dir: Path) -> str:
    global _RUNTIME_API_KEY
    if _RUNTIME_API_KEY:
        return _RUNTIME_API_KEY
    for path in (
        pipeline_dir / ".credentials.yaml",
        pipeline_dir.parent.parent / ".credentials.yaml",
    ):
        if not path.is_file():
            continue
        try:
            value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise LibrarianError("credentials file could not be read") from exc
        if not isinstance(value, Mapping):
            continue
        for raw_key, raw_value in value.items():
            key = str(raw_key).strip().casefold()
            if key in {"librarian", "librarian_api_key"} and raw_value:
                _RUNTIME_API_KEY = str(raw_value).strip()
                return _RUNTIME_API_KEY
    raise LibrarianError("Librarian API key is missing")


def step_registry() -> Mapping[str, Any]:
    from engine_launcher.engine.registry import STEP_REGISTRY

    return STEP_REGISTRY


@register_step("denoise.librarian_managed_pipeline")
async def librarian_managed_pipeline(
    ctx: Any, params: dict[str, Any]
) -> tuple[bool, str | None]:
    pipeline_dir = Path(ctx.pipeline_dir)
    try:
        key = load_api_key(pipeline_dir)
        manager = ManagedPipeline(
            client=LibrarianClient(
                str(params.get("base_url") or DEFAULT_BASE_URL),
                key,
                timeout_sec=float(params.get("timeout_sec", 30)),
            ),
            journal=JournalStore(pipeline_dir / ".librarian-state"),
            review=GitHubReview(),
            registry=step_registry(),
        )
        return await manager.run(ctx, params)
    except LibrarianError as exc:
        return False, str(exc)
    except Exception as exc:
        return False, f"Librarian integration failed: {type(exc).__name__}: {exc}"
