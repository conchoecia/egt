import gzip
import pytest
from egt.fasta_stats import fasta_statistics


@pytest.mark.parametrize("block_size", [1, 5, 10, 64, 1024])
@pytest.mark.parametrize("compressed", [False, True])
def test_statistics_across_record_line_and_block_boundaries(
    tmp_path, block_size, compressed
):
    text = (
        b">a\r\n"
        + b"g" * 40
        + b"n" * 9
        + b"\r\n"
        + b"N" * 11
        + b"\n>b\n"
        + b"N" * 10
        + b"A" * 20
        + b"\n>c\n"
        + b"N" * 9
        + b"T"
    )
    path = tmp_path / "input"
    path.write_bytes(gzip.compress(text) if compressed else text)
    result = fasta_statistics(path, block_size)
    assert (result["scaffold_N50"], result["scaffold_L50"]) == (60, 1)
    assert result["number_of_gaps"] == 2
    assert (result["GC_content"], result["fraction_Ns"]) == (0.4, 0.39)


def test_marker_free_chromosome_and_external_counts():
    import json
    import pandas as pd
    from egt.chromosome_counts import add_counts

    data = pd.DataFrame(
        [
            dict(
                sample="lungfish-1-GCF019279795.1",
                taxid=1,
                number_of_chromosomes=26,
                num_scaffolds=27,
            )
        ]
    )
    support = pd.DataFrame(
        [
            dict(
                accession="GCF_019279795.1",
                retained_fasta_records=27,
                assembly_supported_chromosomes=17,
            )
        ]
    )
    external = pd.DataFrame(
        [
            dict(
                taxid=1,
                count=34,
                convention="diploid",
                evidence_type="measured",
                source="synthetic observation",
                evidence="metaphase spread",
            )
        ]
    )
    row = add_counts(data, support, external).iloc[0]
    assert (
        row.marker_bearing_records,
        row.retained_fasta_records,
        row.assembly_supported_chromosomes,
    ) == (26, 27, 17)
    assert json.loads(row.external_karyotypes)[0]["count"] == 34
