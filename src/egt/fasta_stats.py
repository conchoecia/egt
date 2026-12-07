"""Summary statistics of retained FASTA records, streamed in bounded blocks."""

import gzip
import re
import statistics
from bisect import bisect_left
from itertools import accumulate
from pathlib import Path


def fasta_statistics(path, block_size=4 * 1024 * 1024):
    lengths = []
    gc = ns = gaps = trailing_ns = length = 0
    in_header = seen_record = False
    line_start = True
    with open(path, "rb") as raw:
        compressed = raw.read(2) == b"\x1f\x8b"
        raw.seek(0)
        stream = gzip.GzipFile(fileobj=raw) if compressed else raw
        with stream:
            while block := stream.read(block_size):
                parts = ((b"\n" if line_start else b"") + block).split(b"\n>")
                line_start = block.endswith(b"\n")
                for i, part in enumerate(parts):
                    if i:
                        if seen_record:
                            lengths.append(length)
                        seen_record = in_header = True
                        length = trailing_ns = 0
                    if in_header:
                        _, newline, part = part.partition(b"\n")
                        in_header = not newline
                    seq = part.translate(None, b" \r\n\t").upper()
                    if not seq:
                        continue
                    if not seen_record:
                        raise ValueError("Sequence before first FASTA header")
                    length += len(seq)
                    gc += seq.count(b"G") + seq.count(b"C")
                    ns += seq.count(b"N")
                    # Count only the block where a run first reaches ten bases.
                    extended = b"N" * trailing_ns + seq if trailing_ns else seq
                    gaps += sum(1 for _ in re.finditer(b"N{10,}", extended))
                    gaps -= int(trailing_ns == 10)
                    trailing_ns = min(10, len(extended) - len(extended.rstrip(b"N")))
    if seen_record:
        lengths.append(length)
    total = sum(lengths)
    if not total:
        raise ValueError(f"No sequence bases in {path}")
    lengths.sort(reverse=True)
    index = bisect_left(list(accumulate(lengths)), (total + 1) // 2)
    return dict(
        num_scaffolds=len(lengths),
        GC_content=gc / total,
        genome_size=total,
        median_scaffold_length=statistics.median(lengths),
        mean_scaffold_length=total / len(lengths),
        scaffold_N50=lengths[index],
        scaffold_L50=index + 1,
        longest_scaffold=lengths[0],
        smallest_scaffold=lengths[-1],
        fraction_Ns=ns / total,
        number_of_gaps=gaps,
    )


def write_stats(genome, output):
    values = fasta_statistics(genome)
    Path(output).write_text(
        "".join(f"{key}: {value}\n" for key, value in values.items())
    )
