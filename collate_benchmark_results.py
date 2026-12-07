"""Collate dcgmi (map_dcgmi.sh) benchmark CSVs and SLURM accounting data.

For every ``benchmark/mig_mem_*.csv`` file this script:

1. Extracts the SLURM job id from the filename
   (``mig_mem_3131644.csv`` -> ``3131644``) and labels the run with the
   SLURM job name from ``sacct`` (falling back to the filename when sacct
   is unavailable).
2. Looks for cached ``sacct``/``seff`` output at
   ``benchmark/slurm_<job_id>/sacct.txt`` and
   ``benchmark/slurm_<job_id>/seff.txt``. If present, it parses the saved
   file. If not, it runs ``sacct``/``seff`` and saves successful output to
   the same locations.
3. Warns and skips a saved file that cannot be parsed.
4. Parses the ``fb_used_bytes`` column (DCGM field 1627, framebuffer used in
   bytes, converted to MiB) and reports combined min/max/average memory usage.
   The other dcgmi columns -- capacity/free/reserved (1625/1626/1628) and the
   activity ratios (1001-1005) -- are ignored.
5. Prints a table with:
   Job Script Name, Average Memory Usage, Average Memory Usage %,
   Maximum Memory Usage, Job Walltime.

Each CSV has one row per sample for the job's single MIG entity, so rows are
used directly as per-timestamp samples; no multi-GPU grouping is needed.

``sacct`` and ``seff`` are cluster-only tools. If they are unavailable or
fail, the script continues and uses the CSV timestamps as the walltime
fallback.

Example
-------
    python collate_benchmark_results.py
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

SACCT_FORMAT = "jobid,jobname,avecpu,maxrss,cputime,allocTRES,state"
SLURM_STATE_RE = re.compile(
    r"\b(COMPLETED|FAILED|CANCELLED|TIMEOUT|RUNNING|PENDING|"
    r"OUT_OF_MEMORY|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE)\b"
)


@dataclass
class BenchmarkRecord:
    csv_path: Path
    script_name: str
    job_id: str | None
    memory_samples_mib: list[float] = field(default_factory=list)
    combined_samples_mib: list[float] = field(default_factory=list)
    gpu_samples_mib: dict[str, list[float]] = field(default_factory=dict)
    cycle_widths: list[int] = field(default_factory=list)
    gpu_source: str = "unknown"
    timestamps: list[datetime] = field(default_factory=list)
    seff_walltime: str | None = None
    walltime_source: str = "n/a"
    sacct_file: Path | None = None
    seff_file: Path | None = None
    sacct_state: str | None = None
    sacct_maxrss: str | None = None
    sacct_jobname: str | None = None
    seff_state: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def sample_values(self) -> list[float]:
        """Combined per-timestamp values, or raw rows as a fallback."""
        return self.combined_samples_mib or self.memory_samples_mib

    @property
    def minimum_mib(self) -> float | None:
        return min(self.sample_values) if self.sample_values else None

    @property
    def maximum_mib(self) -> float | None:
        return max(self.sample_values) if self.sample_values else None

    @property
    def average_mib(self) -> float | None:
        values = self.sample_values
        if not values:
            return None
        return sum(values) / len(values)

    @property
    def average_percent_of_max(self) -> float | None:
        average = self.average_mib
        maximum = self.maximum_mib
        if average is None or maximum is None or maximum <= 0:
            return None
        return 100.0 * average / maximum

    @property
    def walltime(self) -> str:
        if self.seff_walltime:
            return self.seff_walltime
        if len(self.timestamps) >= 2:
            seconds = (max(self.timestamps) - min(self.timestamps)).total_seconds()
            if seconds > 0:
                return format_duration(seconds)
        return "N/A"

    def gpu_metrics(self) -> list[dict]:
        """Per-GPU min/max/average, preserving CSV order."""
        groups = self.gpu_samples_mib or {"all": self.memory_samples_mib}
        rows = []
        for gpu, values in groups.items():
            if not values:
                continue
            average = sum(values) / len(values)
            maximum = max(values)
            rows.append(
                {
                    "gpu": gpu,
                    "samples": len(values),
                    "minimum_mib": min(values),
                    "maximum_mib": maximum,
                    "average_mib": average,
                    "average_percent_of_max": (
                        100.0 * average / maximum if maximum > 0 else None
                    ),
                }
            )
        return rows


def format_duration(seconds: float) -> str:
    total = round(seconds)
    days, remainder = divmod(total, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, secs = divmod(remainder, 60)
    if days:
        return f"{days}-{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def significant_four(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.4g}"


def format_memory_mib(value: float | None) -> str:
    """Format min/max memory without scientific notation."""
    if value is None:
        return "N/A"
    return f"{value:,.0f} MiB"


def parse_timestamp(raw: str) -> datetime | None:
    text = raw.strip()
    if not text:
        return None
    formats = (
        "%Y/%m/%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
    )
    for fmt in formats:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


_MEMORY_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*([KMG]i?B|B)?", re.IGNORECASE)


def parse_memory_mib(raw: str) -> float | None:
    """Parse a memory value into MiB.

    dcgmi dmon reports framebuffer fields as bare integer MiB; nvidia-smi
    appends a unit (``MiB``). Both forms are handled.
    """
    match = _MEMORY_RE.search(raw)
    if not match:
        return None
    value = float(match.group(1))
    unit = (match.group(2) or "MiB").lower()
    if unit in ("kib", "kb"):
        return value / 1024.0
    if unit in ("mib", "mb"):
        return value
    if unit in ("gib", "gb"):
        return value * 1024.0
    if unit == "b":
        return value / (1024.0 * 1024.0)
    return value


def find_header(fieldnames: list[str], needle: str) -> str | None:
    for name in fieldnames:
        if name and needle in name.lower():
            return name
    return None


# map_dcgmi.sh now emits a stable ``fb_used_bytes`` column (DCGM field 1627,
# framebuffer used, in bytes).  ``fb_used``/``fbusd`` are the older field 252
# (MiB) names, kept for backward compatibility with earlier CSVs.
_MEMORY_HEADER_NAMES = ("fb_used_bytes", "fb_used", "fbusd")


def find_memory_header(fieldnames: list[str]) -> str | None:
    """Return the column holding framebuffer-used memory (MiB or bytes)."""
    for name in fieldnames:
        if not name:
            continue
        normalized = name.strip().lower()
        if normalized in _MEMORY_HEADER_NAMES:
            return name
    return None


def find_gpu_header(fieldnames: list[str]) -> str | None:
    """Return the column that identifies an individual GPU/entity.

    Checks, in priority order, the identifier columns emitted by dcgmi
    (``mig_uuid``, ``entity_id``) and nvidia-smi (``uuid``/``gpu_uuid``,
    ``index``/``gpu``/``gpu_index``).
    """
    normalized = {name.strip().lower(): name for name in fieldnames if name}
    for candidate in (
        "mig_uuid",
        "entity_id",
        "uuid",
        "gpu_uuid",
        "index",
        "gpu",
        "gpu_index",
    ):
        if candidate in normalized:
            return normalized[candidate]
    return None


def split_cycles(
    rows: list[tuple[datetime | None, float]],
    cycle_gap: float,
) -> list[list[tuple[datetime | None, float]]]:
    """Split nvidia-smi rows into per-sample cycles.

    nvidia-smi prints one row per GPU for each sampling interval. Rows from
    the same interval are milliseconds apart, while intervals are separated
    by the ``-l`` period. A gap threshold recovers the per-GPU rows for legacy
    CSVs that do not contain an index/uuid column.
    """
    groups: list[list[tuple[datetime | None, float]]] = []
    current: list[tuple[datetime | None, float]] = []
    previous: datetime | None = None

    for timestamp, memory in rows:
        if (
            previous is not None
            and timestamp is not None
            and (timestamp - previous).total_seconds() > cycle_gap
        ):
            groups.append(current)
            current = []
        current.append((timestamp, memory))
        if timestamp is not None:
            previous = timestamp

    if current:
        groups.append(current)
    return groups


def parse_csv(
    record: BenchmarkRecord,
    cycle_gap: float = 0.5,
    rows_per_cycle: int = 0,
) -> None:
    with record.csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            record.warnings.append("CSV has no header")
            return

        memory_key = find_memory_header(reader.fieldnames)
        timestamp_key = find_header(reader.fieldnames, "timestamp")
        gpu_key = find_gpu_header(reader.fieldnames)

        if memory_key is None:
            record.warnings.append("No memory column found in CSV")
            return
        if timestamp_key is None:
            record.warnings.append("No timestamp column found in CSV")

        # ``fb_used_bytes`` reports bytes; older columns are already in MiB.
        memory_is_bytes = "bytes" in memory_key.lower()

        raw_rows: list[tuple[datetime | None, float, str | None]] = []
        for row in reader:
            memory = parse_memory_mib(row.get(memory_key, ""))
            if memory is None:
                continue
            if memory_is_bytes:
                memory /= 1024.0 * 1024.0
            timestamp = (
                parse_timestamp(row.get(timestamp_key, ""))
                if timestamp_key
                else None
            )
            gpu_label = row.get(gpu_key, "").strip() if gpu_key else None
            record.memory_samples_mib.append(memory)
            if timestamp is not None:
                record.timestamps.append(timestamp)
            raw_rows.append((timestamp, memory, gpu_label))

        if not raw_rows:
            record.warnings.append("No valid memory samples found")
            return

        def add_groups(
            groups: list[list[tuple[datetime | None, float, str | None]]],
            source: str,
        ) -> None:
            record.gpu_source = source
            max_width = max(len(group) for group in groups)
            for group in groups:
                combined = sum(memory for _, memory, _ in group)
                record.combined_samples_mib.append(combined)
                record.cycle_widths.append(len(group))

                for position, (_, memory, gpu_label) in enumerate(group):
                    if gpu_key:
                        name = gpu_label or "unknown"
                        if name.isdigit():
                            name = f"gpu_{name}"
                    else:
                        name = (
                            "all" if max_width == 1 else f"gpu_{position}"
                        )
                    record.gpu_samples_mib.setdefault(name, []).append(memory)

            if len(set(record.cycle_widths)) > 1:
                record.warnings.append(
                    "Cycle widths vary; some timestamps have fewer GPU rows. "
                    "Combined values sum only the rows that were present."
                )

        if rows_per_cycle > 0:
            groups = [
                raw_rows[start : start + rows_per_cycle]
                for start in range(0, len(raw_rows), rows_per_cycle)
            ]
            add_groups(groups, "rows-per-cycle")
            return

        if not any(timestamp is not None for timestamp, _, _ in raw_rows):
            # Without timestamps we cannot combine rows into a timestamp.
            record.gpu_source = "all"
            record.combined_samples_mib = list(record.memory_samples_mib)
            record.cycle_widths = [1] * len(record.memory_samples_mib)
            record.gpu_samples_mib["all"] = list(record.memory_samples_mib)
            record.warnings.append(
                "No parsable timestamps; cannot combine GPUs per timestamp. "
                "Use --rows-per-cycle or add a timestamp column."
            )
            return

        timed = [(timestamp, memory) for timestamp, memory, _ in raw_rows]
        cycle_groups = split_cycles(timed, cycle_gap)
        if not cycle_groups:
            record.warnings.append("No timestamp groups found")
            return

        # ``split_cycles`` preserves file order, so the cycle lengths map
        # directly onto consecutive slices of raw_rows, labels included.
        raw_groups = []
        offset = 0
        for group in cycle_groups:
            raw_groups.append(raw_rows[offset : offset + len(group)])
            offset += len(group)

        if gpu_key:
            add_groups(raw_groups, gpu_key)
        else:
            add_groups(raw_groups, "cycle")
            record.warnings.append(
                "GPU names are positional (gpu_0, gpu_1, ...) inferred from "
                "timestamp cycles; add an index/uuid/mig_uuid column for exact IDs."
            )


def parse_sacct_text(text: str, job_id: str) -> dict | None:
    """Parse ``sacct --parsable2`` output for the job's name/state/maxrss.

    Rows are pipe-delimited: ``jobid|jobname|avecpu|maxrss|cputime|allocTRES|state``.
    The main job row has ``jobid == job_id``; the ``.batch`` step carries MaxRSS.
    """
    if not text.strip():
        return None

    jobname: str | None = None
    state: str | None = None
    maxrss: str | None = None

    for line in text.splitlines():
        fields = [field.strip() for field in line.split("|")]
        if not fields or not fields[0]:
            continue
        jobid_field = fields[0]
        if jobid_field == job_id:
            jobname = fields[1] if len(fields) > 1 else None
            state = fields[-1] if len(fields) > 6 else None
        elif jobid_field == f"{job_id}.batch":
            maxrss = fields[3] if len(fields) > 3 else None

    if not jobname and not state:
        return None

    return {
        "jobname": jobname or None,
        "state": state or None,
        "maxrss": maxrss or None,
    }


def parse_seff_text(text: str) -> dict | None:
    """Parse walltime and state from seff output."""
    walltime = None
    state = None
    for line in text.splitlines():
        if "Job Wall-clock time" in line:
            _, _, value = line.partition(":")
            value = value.strip()
            if value:
                walltime = value
        if line.strip().startswith("State:"):
            state_match = SLURM_STATE_RE.search(line)
            if state_match:
                state = state_match.group(1)

    if not walltime:
        return None
    return {"walltime": walltime, "state": state}


def slurm_paths(benchmark_dir: Path, job_id: str) -> tuple[Path, Path, Path]:
    """Return the canonical cache locations for one job.

    Everything is stored under ``benchmark/slurm_<job_id>/``:
        sacct.txt
        seff.txt
    """
    slurm_dir = benchmark_dir / f"slurm_{job_id}"
    return slurm_dir, slurm_dir / "sacct.txt", slurm_dir / "seff.txt"


def run_tool(
    command: list[str],
    output_path: Path,
    error_path: Path,
) -> tuple[bool, str]:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except FileNotFoundError:
        return False, f"{command[0]} not found"
    except subprocess.TimeoutExpired:
        return False, f"{command[0]} timed out after 60 seconds"
    except OSError as exc:
        return False, f"{command[0]} failed: {exc}"

    if result.returncode != 0:
        error_path.write_text(result.stderr or result.stdout, encoding="utf-8")
        return False, f"{command[0]} exited with code {result.returncode}"
    output_path.write_text(result.stdout, encoding="utf-8")
    return True, result.stdout


def collect_record(
    csv_path: Path,
    benchmark_dir: Path,
    sacct_path: str | None,
    seff_path: str | None,
    cycle_gap: float = 0.5,
    rows_per_cycle: int = 0,
) -> BenchmarkRecord:
    stem = csv_path.stem
    match = re.match(r"^(?P<name>.+)_(?P<jobid>\d+)$", stem)
    if match:
        script_name = match.group("name")
        job_id = match.group("jobid")
    else:
        script_name = stem
        job_id = None

    record = BenchmarkRecord(
        csv_path=csv_path,
        script_name=script_name,
        job_id=job_id,
    )
    parse_csv(record, cycle_gap=cycle_gap, rows_per_cycle=rows_per_cycle)
    if record.timestamps:
        record.walltime_source = "csv"

    if job_id is None:
        record.warnings.append("No job id in filename; skipped sacct/seff")
        return record

    slurm_dir, sacct_file, seff_file = slurm_paths(benchmark_dir, job_id)

    # --- sacct: reuse benchmark/slurm_<job_id>/sacct.txt first. ---
    if sacct_file.exists():
        parsed = parse_sacct_text(
            sacct_file.read_text(encoding="utf-8", errors="replace"),
            job_id,
        )
        if parsed is None:
            record.warnings.append(
                f"sacct: could not parse saved file {sacct_file}; skipped"
            )
        else:
            record.sacct_file = sacct_file
            record.sacct_state = parsed["state"]
            record.sacct_maxrss = parsed["maxrss"]
            record.sacct_jobname = parsed["jobname"]
            if record.sacct_jobname:
                record.script_name = record.sacct_jobname
    elif sacct_path:
        slurm_dir.mkdir(parents=True, exist_ok=True)
        ok, message = run_tool(
            [
                sacct_path,
                "-j",
                job_id,
                f"--format={SACCT_FORMAT}",
                "--parsable2",
                "--noheader",
            ],
            sacct_file,
            slurm_dir / "sacct.err.txt",
        )
        if ok:
            parsed = parse_sacct_text(message, job_id)
            if parsed is None:
                record.warnings.append(
                    f"sacct: could not parse output for job {job_id}; skipped"
                )
            else:
                record.sacct_file = sacct_file
                record.sacct_state = parsed["state"]
                record.sacct_maxrss = parsed["maxrss"]
                record.sacct_jobname = parsed["jobname"]
                if record.sacct_jobname:
                    record.script_name = record.sacct_jobname
        else:
            record.warnings.append(f"sacct: {message}")
    else:
        record.warnings.append(
            f"sacct: not found and no saved output at {sacct_file}; skipped"
        )

    # --- seff: reuse benchmark/slurm_<job_id>/seff.txt first. ---
    if seff_file.exists():
        parsed = parse_seff_text(
            seff_file.read_text(encoding="utf-8", errors="replace")
        )
        if parsed is None:
            record.warnings.append(
                f"seff: could not parse saved file {seff_file}; skipped"
            )
        else:
            record.seff_file = seff_file
            record.seff_walltime = parsed["walltime"]
            record.seff_state = parsed["state"]
            record.walltime_source = "seff"
    elif seff_path:
        slurm_dir.mkdir(parents=True, exist_ok=True)
        ok, message = run_tool(
            [seff_path, job_id],
            seff_file,
            slurm_dir / "seff.err.txt",
        )
        if ok:
            parsed = parse_seff_text(message)
            if parsed is None:
                record.warnings.append(
                    f"seff: could not parse output for job {job_id}; skipped"
                )
            else:
                record.seff_file = seff_file
                record.seff_walltime = parsed["walltime"]
                record.seff_state = parsed["state"]
                record.walltime_source = "seff"
        else:
            record.warnings.append(f"seff: {message}")
    else:
        record.warnings.append(
            f"seff: not found and no saved output at {seff_file}; skipped"
        )

    return record


def print_table(records: list[BenchmarkRecord]) -> None:
    headers = [
        "Job Script Name",
        "Average Memory Usage (MiB)",
        "Average Memory Usage %",
        "Maximum Memory Usage (MiB)",
        "Job Walltime",
    ]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|")
    for record in records:
        percent = record.average_percent_of_max
        print(
            "| "
            + " | ".join(
                [
                    record.script_name,
                    f"{significant_four(record.average_mib)} MiB",
                    "N/A" if percent is None else f"{percent:.4g}%",
                    format_memory_mib(record.maximum_mib),
                    record.walltime,
                ]
            )
            + " |"
        )


def print_details(records: list[BenchmarkRecord]) -> None:
    print("\nDetails:")
    for record in records:
        gpu_details = []
        for gpu in record.gpu_metrics():
            gpu_details.append(
                f"{gpu['gpu']}: n={gpu['samples']}, "
                f"min={format_memory_mib(gpu['minimum_mib'])}, "
                f"avg={significant_four(gpu['average_mib'])} MiB, "
                f"max={format_memory_mib(gpu['maximum_mib'])}"
            )
        details = [
            f"file={record.csv_path.name}",
            f"job_id={record.job_id or 'N/A'}",
            (
                f"samples={len(record.combined_samples_mib)} timestamps "
                f"from {len(record.memory_samples_mib)} rows"
            ),
            f"combined_min={format_memory_mib(record.minimum_mib)}",
            f"combined_avg={significant_four(record.average_mib)} MiB",
            f"combined_max={format_memory_mib(record.maximum_mib)}",
            f"gpu_source={record.gpu_source}",
            f"walltime_source={record.walltime_source}",
        ]
        if record.cycle_widths:
            details.append(
                "cycle_widths="
                + ",".join(str(width) for width in sorted(set(record.cycle_widths)))
            )
        if record.sacct_file:
            details.append(
                f"sacct={record.sacct_file} "
                f"(state={record.sacct_state or 'N/A'}, "
                f"maxrss={record.sacct_maxrss or 'N/A'})"
            )
        if record.seff_file:
            details.append(
                f"seff={record.seff_file} "
                f"(state={record.seff_state or 'N/A'})"
            )
        print(f"- {record.script_name}: " + ", ".join(details))
        if gpu_details:
            print("  gpus: " + "; ".join(gpu_details))
        for warning in record.warnings:
            print(f"  warning: {warning}")


def write_summary(records: list[BenchmarkRecord], outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    csv_path = outdir / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "job_script_name",
                "job_id",
                "average_memory_mib",
                "average_memory_pct_of_max",
                "maximum_memory_mib",
                "minimum_memory_mib",
                "timestamp_samples",
                "raw_rows",
                "job_walltime",
                "walltime_source",
                "gpu_source",
                "gpu_count",
            ]
        )
        for record in records:
            writer.writerow(
                [
                    record.script_name,
                    record.job_id or "",
                    significant_four(record.average_mib),
                    "N/A"
                    if record.average_percent_of_max is None
                    else f"{record.average_percent_of_max:.4g}",
                    "N/A" if record.maximum_mib is None else f"{record.maximum_mib:.0f}",
                    "N/A" if record.minimum_mib is None else f"{record.minimum_mib:.0f}",
                    len(record.combined_samples_mib),
                    len(record.memory_samples_mib),
                    record.walltime,
                    record.walltime_source,
                    record.gpu_source,
                    len(record.gpu_samples_mib),
                ]
            )

    md_path = outdir / "summary.md"
    with md_path.open("w", encoding="utf-8") as fh:
        headers = [
            "Job Script Name",
            "Average Memory Usage (MiB)",
            "Average Memory Usage %",
            "Maximum Memory Usage (MiB)",
            "Job Walltime",
        ]
        fh.write("| " + " | ".join(headers) + " |\n")
        fh.write(
            "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|\n"
        )
        for record in records:
            percent = record.average_percent_of_max
            fh.write(
                "| "
                + " | ".join(
                    [
                        record.script_name,
                        f"{significant_four(record.average_mib)} MiB",
                        "N/A" if percent is None else f"{percent:.4g}%",
                        format_memory_mib(record.maximum_mib),
                        record.walltime,
                    ]
                )
                + " |\n"
            )

    print(f"\nSaved {csv_path}")
    print(f"Saved {md_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collate dcgmi (map_dcgmi.sh) benchmark CSVs with SLURM sacct/seff data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--benchmark-dir", type=Path, default=Path("benchmark"))
    parser.add_argument(
        "--outdir", type=Path, default=Path("benchmark/collated")
    )
    parser.add_argument(
        "--cycle-gap",
        type=float,
        default=0.5,
        help=(
            "Seconds between rows from different nvidia-smi cycles. Used only "
            "for legacy CSVs without an index/uuid column."
        ),
    )
    parser.add_argument(
        "--rows-per-cycle",
        type=int,
        default=0,
        help=(
            "Override cycle detection for legacy CSVs by grouping this many "
            "rows per GPU cycle (e.g. 4). 0 means infer from timestamps."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    csv_files = sorted(args.benchmark_dir.glob("mig_mem_*.csv"))
    if not csv_files:
        print(
            f"No mig_mem_*.csv files found in {args.benchmark_dir}",
            file=sys.stderr,
        )
        return 1

    sacct_path = shutil.which("sacct")
    seff_path = shutil.which("seff")

    if args.cycle_gap <= 0:
        print("--cycle-gap must be positive", file=sys.stderr)
        return 2
    if args.rows_per_cycle < 0:
        print("--rows-per-cycle must be >= 0", file=sys.stderr)
        return 2

    records = [
        collect_record(
            csv_path,
            args.benchmark_dir,
            sacct_path,
            seff_path,
            cycle_gap=args.cycle_gap,
            rows_per_cycle=args.rows_per_cycle,
        )
        for csv_path in csv_files
    ]

    print_table(records)
    print_details(records)
    write_summary(records, args.outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
