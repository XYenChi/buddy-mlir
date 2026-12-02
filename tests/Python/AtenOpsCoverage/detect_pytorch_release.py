#!/usr/bin/env python3
"""Select a stable PyTorch release and its reusable ATen audit, if available."""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from run_pytorch_release_audit import (
    RELEASE_SUMMARY,
    REPORT_VERSION,
    SUITE,
    catalog_file_hashes,
    read_json,
)


def gh_api(*args: str):
    return json.loads(subprocess.check_output(["gh", "api", *args], text=True))


def resolve_release() -> tuple[str, str]:
    release = gh_api("repos/pytorch/pytorch/releases/latest")
    tag = release["tag_name"]
    if (
        release["draft"]
        or release["prerelease"]
        or not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag)
    ):
        raise RuntimeError(f"Unexpected PyTorch release tag: {tag}")
    ref = f"refs/tags/{tag}"
    refs = dict(
        reversed(line.split())
        for line in subprocess.check_output(
            [
                "git",
                "ls-remote",
                "--exit-code",
                "https://github.com/pytorch/pytorch.git",
                ref,
                f"{ref}^{{}}",
            ],
            text=True,
        ).splitlines()
    )
    revision = refs.get(f"{ref}^{{}}", refs.get(ref, ""))
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise RuntimeError(f"Could not resolve PyTorch tag: {tag}")
    return tag, revision


def artifact_name(tag: str, revision: str, hashes: dict[str, str]) -> str:
    baseline = hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return f"pytorch-aten-report-v{REPORT_VERSION}-{tag}-{revision}-{baseline}"


def release_published(
    path: Path, tag: str, revision: str, hashes: dict[str, str]
) -> bool:
    try:
        report = read_json(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    return (
        isinstance(report, dict)
        and report.get("report_version") == REPORT_VERSION
        and report.get("audit_status") in ("complete", "complete_with_findings")
        and report.get("pytorch_tag") == tag
        and report.get("pytorch_source_revision") == revision
        and report.get("catalog_files_sha256") == hashes
    )


def find_cached_report(
    repository: str, repository_id: int, workflow: str, branch: str, name: str
) -> tuple[int, int, str] | None:
    endpoint = f"repos/{repository}/actions"
    pages = gh_api(
        "--method",
        "GET",
        "--paginate",
        "--slurp",
        f"{endpoint}/artifacts",
        "-f",
        f"name={name}",
        "-F",
        "per_page=100",
    )
    artifacts = sorted(
        (artifact for page in pages for artifact in page["artifacts"]),
        key=lambda artifact: (artifact["created_at"], artifact["id"]),
        reverse=True,
    )
    for artifact in artifacts:
        producer = artifact.get("workflow_run") or {}
        if (
            artifact["expired"]
            or artifact["name"] != name
            or producer.get("repository_id") != repository_id
            or producer.get("head_repository_id") != repository_id
            or producer.get("head_branch") != branch
        ):
            continue
        run_id = producer["id"]
        run = gh_api(f"{endpoint}/runs/{run_id}")
        head = run["head_sha"]
        if (
            re.fullmatch(r"[a-f0-9]{40}", head)
            and head == producer.get("head_sha")
            and run["status"] == "completed"
            and run["event"] in ("schedule", "workflow_dispatch")
            and run["head_branch"] == branch
            and run["path"].split("@", 1)[0] == workflow
        ):
            return run_id, artifact["id"], head
    return None


def main() -> None:
    tag, revision = resolve_release()
    hashes = catalog_file_hashes(SUITE)
    name = artifact_name(tag, revision, hashes)
    run_audit = True
    cached = None
    if os.environ["GITHUB_EVENT_NAME"] == "schedule":
        if release_published(SUITE / RELEASE_SUMMARY, tag, revision, hashes):
            run_audit = False
            print(
                f"PyTorch {tag} is already published for these catalog files."
            )
        else:
            repository = os.environ["GITHUB_REPOSITORY"]
            workflow = (
                os.environ["GITHUB_WORKFLOW_REF"]
                .removeprefix(repository + "/")
                .split("@", 1)[0]
            )
            cached = find_cached_report(
                repository,
                int(os.environ["GITHUB_REPOSITORY_ID"]),
                workflow,
                os.environ["GITHUB_REF_NAME"],
                name,
            )
            if cached is not None:
                run_audit = False
                print(
                    f"Reusing the complete PyTorch {tag} audit from run {cached[0]}."
                )

    with Path(os.environ["GITHUB_OUTPUT"]).open(
        "a", encoding="utf-8"
    ) as output:
        print(
            f"tag={tag}",
            f"revision={revision}",
            f"artifact={name}",
            f"run_audit={str(run_audit).lower()}",
            sep="\n",
            file=output,
        )
        if cached is not None:
            run_id, artifact_id, buddy_revision = cached
            print(
                f"report_run_id={run_id}",
                f"report_artifact_id={artifact_id}",
                f"report_buddy_revision={buddy_revision}",
                sep="\n",
                file=output,
            )


if __name__ == "__main__":
    main()
