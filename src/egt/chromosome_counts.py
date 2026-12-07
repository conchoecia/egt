"""Join deposited-record counts and independent karyotype observations to samples."""

import json

import pandas as pd


def add_counts(samples, coverage=None, karyotypes=None):
    out = samples.copy()
    if "marker_bearing_records" not in out and "number_of_chromosomes" in out:
        # Older manifold tables stored the distinct marker-bearing FASTA IDs here.
        out["marker_bearing_records"] = out["number_of_chromosomes"]
    if "num_scaffolds" in out:
        out["retained_fasta_records"] = out["num_scaffolds"]
    if coverage is not None:
        acc = out.get("Assembly Accession")
        if acc is None or acc.isna().any():
            fields = out["sample"].str.extract(r"-(GC[AF])_?(\d+\.\d+)$")
            parsed = fields[0] + "_" + fields[1]
            acc = parsed if acc is None else acc.fillna(parsed)
        table = coverage.set_index("accession", verify_integrity=True)
        out["assembly_supported_chromosomes"] = acc.map(
            table.assembly_supported_chromosomes
        )
        reported = acc.map(table.retained_fasta_records)
        if "retained_fasta_records" in out:
            both = reported.notna() & out.retained_fasta_records.notna()
            if not reported[both].eq(out.loc[both, "retained_fasta_records"]).all():
                raise ValueError(
                    "Retained FASTA record count differs from Chrombase accession inventory"
                )
            out["retained_fasta_records"] = out.retained_fasta_records.fillna(reported)
        else:
            out["retained_fasta_records"] = reported
    if karyotypes is not None:
        fields = ["taxid", "count", "convention", "evidence_type", "source", "evidence"]
        records = karyotypes[fields].copy()
        if (
            records.isna().any().any()
            or (records.astype(str).apply(lambda col: col.str.strip()).eq(""))
            .any()
            .any()
            or not records.evidence_type.isin(["measured", "inferred"]).all()
            or not records.convention.isin(["haploid", "diploid"]).all()
        ):
            raise ValueError(
                "Each karyotype requires provenance, convention and measured/inferred evidence"
            )
        values = pd.to_numeric(records["count"], errors="raise")
        if ((values <= 0) | (values % 1 != 0)).any():
            raise ValueError("Karyotype counts must be positive integers")
        records["count"] = values.astype(int)
        records["taxid"] = pd.to_numeric(records.taxid, errors="raise").astype("Int64")
        if (records.taxid <= 0).any():
            raise ValueError("Each external observation requires a positive NCBI taxid")
        lookup = {
            taxid: json.dumps(group.to_dict("records"), sort_keys=True)
            for taxid, group in records.groupby("taxid")
        }
        out["external_karyotypes"] = (
            pd.to_numeric(out.taxid, errors="coerce").map(lookup).fillna("[]")
        )
    return out
