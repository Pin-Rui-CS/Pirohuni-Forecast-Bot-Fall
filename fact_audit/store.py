"""Keep fact-audit results in the forecast library (Supabase storage).

    python -m fact_audit.store save  --question-id 47075 --audit-run 47846463877 --dir fact-audit
    python -m fact_audit.store fetch --question-id 47075 [--audit-run ID] --out <dir>
    python -m fact_audit.store list  [--question-id 47075]

One audit = one file: forecast-runs/fact-audits/q<question>/<audit run>.tar.xz,
the whole results folder (v1/ and v2/, model replies included). The stored
forecast runs it read (_downloads/) are left out: they are already in the
library. <audit run> is the GitHub run id of the audit job, so a later audit of
the same question is stored beside the earlier one, never over it.

Without SUPABASE_URL and SUPABASE_SERVICE_KEY, save prints a notice and exits 0.
"""
from __future__ import annotations

import argparse
import io
import os
import re
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import dotenv  # noqa: E402

from eval_tools.supabase_rest import SupabaseREST  # noqa: E402

BUCKET = "forecast-runs"
PREFIX = "fact-audits"
SKIP_DIRS = {"_downloads", "__pycache__"}


def blob_path(question_id: str, audit_run: str) -> str:
    return f"{PREFIX}/q{question_id}/{audit_run}.tar.xz"


def pack(directory: str) -> bytes:
    """The results folder as an xz tarball, paths relative to it, _downloads/ left out."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz", preset=9) as tar:
        for here, dirs, files in os.walk(directory):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for name in sorted(files):
                full = os.path.join(here, name)
                tar.add(full, arcname=os.path.relpath(full, directory).replace(os.sep, "/"))
    return buffer.getvalue()


def unpack(data: bytes, out: str) -> list[str]:
    """Extract into ``out``; refuses any member that would land outside it."""
    out_abs = os.path.abspath(out)
    names = []
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tar:
        for member in tar.getmembers():
            target = os.path.abspath(os.path.join(out_abs, member.name))
            if not member.isfile() or os.path.commonpath([out_abs, target]) != out_abs:
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with tar.extractfile(member) as src, open(target, "wb") as dst:
                dst.write(src.read())
            names.append(member.name)
    return names


def stored(client: SupabaseREST, question_id: str) -> list[str]:
    """Audit run ids stored for a question, oldest first (GitHub run ids increase)."""
    runs = []
    for entry in client.list_objects(BUCKET, f"{PREFIX}/q{question_id}"):
        m = re.fullmatch(r"(.+)\.tar\.xz", entry.get("name") or "")
        if m and entry.get("id") is not None:
            runs.append(m.group(1))
    return sorted(runs, key=lambda r: (len(r), r))


def save(client: SupabaseREST, question_id: str, audit_run: str, directory: str) -> tuple[str, int]:
    data = pack(directory)
    path = blob_path(question_id, audit_run)
    client.upload(BUCKET, path, data, "application/x-xz")
    return path, len(data)


def fetch(client: SupabaseREST, question_id: str, out: str, audit_run: str | None = None) -> str:
    if not audit_run:
        runs = stored(client, question_id)
        if not runs:
            raise SystemExit(f"no stored fact audit for question {question_id}")
        audit_run = runs[-1]
    names = unpack(client.download(BUCKET, blob_path(question_id, audit_run)), out)
    return f"{audit_run}: {len(names)} files into {out}"


def main(argv: list[str] | None = None) -> int:
    dotenv.load_dotenv(os.path.join(ROOT, ".env"))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("save", "fetch", "list"))
    parser.add_argument("--question-id")
    parser.add_argument("--audit-run", help="GitHub run id of the audit job")
    parser.add_argument("--dir", default="fact-audit", help="save: the results folder")
    parser.add_argument("--out", help="fetch: where to extract")
    args = parser.parse_args(argv)

    client = SupabaseREST.from_env()
    if client is None:
        print("SUPABASE_URL / SUPABASE_SERVICE_KEY not set: nothing stored")
        return 0
    with client:
        if args.action == "save":
            if not (args.question_id and args.audit_run):
                parser.error("save needs --question-id and --audit-run")
            if not os.path.isdir(args.dir):
                print(f"{args.dir} does not exist: nothing to store")
                return 0
            path, size = save(client, args.question_id, args.audit_run, args.dir)
            print(f"stored {BUCKET}/{path} ({size:,} bytes)")
        elif args.action == "fetch":
            if not (args.question_id and args.out):
                parser.error("fetch needs --question-id and --out")
            print(fetch(client, args.question_id, args.out, args.audit_run))
        else:
            qids = [args.question_id] if args.question_id else sorted(
                e["name"][1:] for e in client.list_objects(BUCKET, PREFIX) if e.get("id") is None)
            for q in qids:
                print(q, ", ".join(stored(client, q)) or "-")
    return 0


if __name__ == "__main__":
    sys.exit(main())
