"""omniphyl CLI — `omniphyl annotate`, `profile`, and `screen`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def _common_model_args(ap):
    ap.add_argument("--model", required=True, type=Path,
                    help="OmniPhyl checkpoint (.pt) with vocab/tree/args")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "cuda"])
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--flat-prior-tau", type=float, default=None,
                    help="override flat-head prior tau for known-class "
                         "relative abundance; p_ood always uses the "
                         "checkpoint's training tau. Default: profile "
                         "uses the checkpoint training tau; screen "
                         "uses 0.0 (prior-balanced likelihood)")
    ap.add_argument("--conf-tau", type=float, default=0.5,
                    help="minimum path confidence to emit a rank call")
    ap.add_argument("--anc-tau", type=float, default=0.2,
                    help="minimum weakest-ancestor prob for a rank call")
    ap.add_argument("--pool-weighting", choices=["uniform", "entropy"],
                    default="uniform",
                    help="multi-window pooled-call weighting: uniform "
                         "mean logp, or entropy-weighted (1 - H/log C) "
                         "to suppress near-uniform windows")
    ap.add_argument("--quiet", action="store_true")


def _annotate_parser(sub):
    ap = sub.add_parser("annotate",
                        help="annotate contigs with gene models + "
                             "taxonomy (GFF3, tracks, report)")
    _common_model_args(ap)
    ap.add_argument("--fasta", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path,
                    help="output prefix; writes PREFIX.{gff3,report.md,"
                         "report.json,coding.bedGraph,boundary.bedGraph,"
                         "frame.bedGraph,coding_regions.bed,"
                         "contig_summary.tsv}")
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--bin-width", type=int, default=0,
                    help="aggregation bin width in bp "
                         "(0 = gcd(stride, 50))")
    # LexicMap evidence
    le = ap.add_argument_group("lexicmap evidence")
    le.add_argument("--lexicmap-bed", type=Path, default=None,
                    help="LexicMap BED6 HSP intervals")
    le.add_argument("--lexicmap-bedgraph", type=Path, default=None,
                    help="bedGraph overlap-density track (no per-hit "
                         "filters possible)")
    le.add_argument("--lexicmap-tsv", type=Path, default=None,
                    help="raw LexicMap TSV (retains full per-HSP metadata)")
    le.add_argument("--lexicmap-source", choices=["rnaseq", "genomic"],
                    default="rnaseq",
                    help="index provenance: rnaseq enables splice/UTR "
                         "interpretation of endpoints; genomic treats "
                         "coverage as weak conservation evidence only")
    le.add_argument("--lexicmap-min-score", type=float, default=150.0,
                    help="minimum bitscore for partner HSPs of an "
                         "anchored split alignment")
    le.add_argument("--lexicmap-min-single-score", type=float,
                    default=300.0,
                    help="minimum bitscore for unchained (singleton) "
                         "HSPs -- stricter than the partner floor so "
                         "distant/repetitive hits need split "
                         "alignments to count")
    le.add_argument("--lexicmap-min-len", type=int, default=60)
    le.add_argument("--lexicmap-min-intron-support", type=int,
                    default=1,
                    help="minimum split alignments corroborating an "
                         "intron candidate")
    le.add_argument("--lexicmap-max-per-run", type=int, default=2,
                    help="per-SRA-run depth cap per bin")
    le.add_argument("--evidence-weight", type=float, default=0.25,
                    help="w_ev log-space boost of d~(x) into coding score")
    # decoding
    dec = ap.add_argument_group("decoding")
    dec.add_argument("--kingdom", default="auto",
                     choices=["auto", "prokaryote", "eukaryote", "viral"])
    dec.add_argument("--genetic-code", default="auto",
                     help="NCBI genetic code id, or 'auto' to infer "
                          "code-4 (TGA recoding) from in-frame codon usage")
    dec.add_argument("--min-cds-len", type=int, default=90)
    dec.add_argument("--coding-threshold", type=float, default=0.45)
    dec.add_argument("--boundary-threshold", type=float, default=0.25)
    dec.add_argument("--domain-threshold", type=float, default=0.5)
    dec.add_argument("--min-intron", type=int, default=35)
    dec.add_argument("--max-intron", type=int, default=None,
                     help="intron length cap; default None resolves "
                     "the clade-conditioned cap in the refiner "
                     "decoder (legacy non-refiner decoder uses 5000)")
    dec.add_argument("--ablate", default="",
                     help="comma-separated evidence streams to disable "
                          "post-aggregation (contribution audit): "
                          "frame,flags,region,coding,boundary,evidence,"
                          "domains")
    dec.add_argument("--tracks-only", action="store_true",
                     help="skip Stage-2 ORF/intron decoding; emit "
                          "coarse coding-region BED/bedGraph tracks "
                          "plus taxonomy report only")
    dec.add_argument("--refiner", type=Path, default=None,
                     help="Stage-2 neural refiner .pt (default: use "
                          "refiner bundled in the model checkpoint "
                          "when present)")
    dec.add_argument("--no-refiner", action="store_true",
                     help="force the heuristic Stage-2 decoder even "
                          "when a refiner is bundled")
    return ap


def _common_unit_args(ap):
    """Shared input/unit/clustering/host args used by profile + screen."""
    ap.add_argument("inputs", nargs="+", type=Path,
                    help="FASTA/FASTQ files (gz ok)")
    ap.add_argument("--reads2", type=Path, default=None,
                    help="mate-2 file for paired-end reads")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--mode", choices=["auto", "contig", "precontig",
                                       "raw"], default="auto")
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--stride", type=int, default=250)
    ap.add_argument("--domain-threshold", type=float, default=0.5)
    # pre-contig clustering + assembly
    cl = ap.add_argument_group("pre-contig clustering")
    cl.add_argument("--cluster-k", type=int, default=21)
    cl.add_argument("--cluster-min-shared", type=int, default=2)
    cl.add_argument("--cluster-max-kmer-freq", type=float, default=0.10)
    cl.add_argument("--cluster-max-reads", type=int, default=100_000,
                    help="safety bound on reads per cluster "
                         "(default: 100000). Deliberately far above "
                         "any real pileup locus: clusters are never "
                         "split at depth, and hit verdicts use "
                         "distinct k-mer breadth so this cannot "
                         "affect results -- it only guards RAM "
                         "against pathological connectivity blobs")
    cl.add_argument("--min-overlap", type=int, default=30,
                    help="min suffix-prefix overlap for unitig merge")
    cl.add_argument("--pack-below", type=int, default=300,
                    help="assembled seqs shorter than this are "
                         "'N'-packed into virtual <=500 bp fragments "
                         "instead of strided as real pre-contigs")
    cl.add_argument("--pool-reads", action="store_true",
                    help="skip unitig assembly: clusters only define "
                         "pooling groups, each member read is its own "
                         "model input")
    cl.add_argument("--read-block", type=int, default=500_000,
                    help="reads are buffered in blocks of this many "
                         "records while building the disk-backed "
                         "k-mer index, bounding peak memory on "
                         "metagenome-scale inputs (default: 500000). "
                         "Clustering itself is global — this only "
                         "affects I/O granularity, not results")
    ap.add_argument("--host-filter", type=Path, default=None,
                    help="host reference FASTA (e.g. GRCh38): reads/"
                         "contigs whose canonical-kmer containment in "
                         "this sketch exceeds --host-min-contain are "
                         "dropped before profiling")
    ap.add_argument("--host-min-contain", type=float, default=0.5,
                    help="k-mer containment fraction at which a unit "
                         "is called host-derived (default 0.5)")


def _profile_parser(sub):
    ap = sub.add_parser("profile",
                        help="taxonomic + Pfam profiling of contigs or reads")
    _common_model_args(ap)
    _common_unit_args(ap)
    return ap


def _screen_parser(sub):
    ap = sub.add_parser(
        "screen",
        help="pathogen & biosecurity screening against a curated panel")
    _common_model_args(ap)
    ap.set_defaults(anc_tau=0.25)
    _common_unit_args(ap)
    ps = ap.add_argument_group("panel & target selection")
    ps.add_argument("--panel", default="surveillance",
                    help="preset {priority,surveillance,human,brc-all} "
                         "or path to a custom panel TSV "
                         "(default: surveillance)")
    ps.add_argument("--targets", default="",
                    help="comma-separated extra taxon names or NCBI "
                         "taxids to watch as priority targets (e.g. "
                         "'Vibrio cholerae,Filoviridae')")
    ps.add_argument("--include-opportunists", action="store_true",
                    help="promote opportunist_commensal hits (E. coli, "
                         "Candida albicans, etc.) into hits.tsv "
                         "instead of indicators.tsv (use for sterile "
                         "clinical sites)")
    th = ap.add_argument_group("detection & specificity thresholds")
    th.add_argument("--unit-conf-tau", type=float, default=0.65,
                    help="min path confidence for a unit to support a "
                         "target (default: 0.65)")
    th.add_argument("--margin-tau", type=float, default=0.50,
                    help="min log-odds margin (nats) over runner-up "
                         "class at target rank (default: 0.50)")
    th.add_argument("--novel-conf-tau", type=float, default=0.75,
                    help="min genus/family path confidence for "
                         "NOVEL_LINEAGE alerts (default: 0.75)")
    th.add_argument("--ood-tau", type=float, default=0.35,
                    help="min species p_ood for NOVEL_LINEAGE alerts "
                         "(default: 0.35)")
    th.add_argument("--min-confirm-units", type=int, default=3,
                    help="min independent loci (units each adding "
                         ">=100 unseen k-mers) for CONFIRMED status "
                         "(default: 3)")
    th.add_argument("--min-confirm-bp", type=int, default=450,
                    help="min distinct k-mer bp across supporting "
                         "units for CONFIRMED status in read modes "
                         "(default: 450)")
    th.add_argument("--min-confirm-contig-bp", type=int, default=1500,
                    help="min bp on a single assembled contig, or "
                         "distinct-bp single-locus floor, for "
                         "CONFIRMED status (default: 1500)")
    th.add_argument("--putative-conf-tau", type=float, default=0.80,
                    help="min max-unit path confidence to retain a "
                         "<min-confirm-units trace hit as PUTATIVE "
                         "(default: 0.80)")
    th.add_argument("--putative-margin-tau", type=float, default=1.00,
                    help="min median log-odds margin (nats) for "
                         "PUTATIVE trace hits (default: 1.00)")
    th.add_argument("--min-k3-entropy", type=float, default=0.50,
                    help="min normalized 3-mer Shannon entropy [0,1] "
                         "for the low-complexity gate (default: 0.50)")
    th.add_argument("--max-repeat-frac", type=float, default=0.30,
                    help="max homopolymer/tandem-repeat fraction [0,1] "
                         "for the low-complexity gate (default: 0.30)")
    th.add_argument("--max-evidence-seqs", type=int, default=200,
                    help="cap on sequences written per hit to "
                         ".evidence.fasta (0 = unlimited, "
                         "default: 200)")
    return ap


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="omniphyl",
        description="OmniPhyl inference: annotate + profile + screen")
    ap.add_argument("--version", action="version",
                    version=f"omniphyl {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    _annotate_parser(sub)
    _profile_parser(sub)
    _screen_parser(sub)
    args = ap.parse_args(argv)

    if args.cmd == "annotate":
        from .annotate import run_annotate
        run_annotate(
            model_path=args.model, fasta_path=args.fasta,
            out_prefix=args.out, window=args.window,
            stride=args.stride, bin_width=args.bin_width,
            batch_size=args.batch_size,
            device=args.device, flat_prior_tau=args.flat_prior_tau,
            lexicmap_bed=args.lexicmap_bed,
            lexicmap_bedgraph=args.lexicmap_bedgraph,
            lexicmap_tsv=args.lexicmap_tsv,
            lexicmap_source=args.lexicmap_source,
            lexicmap_min_score=args.lexicmap_min_score,
            lexicmap_min_len=args.lexicmap_min_len,
            lexicmap_min_single_score=args.lexicmap_min_single_score,
            lexicmap_min_intron_support=
            args.lexicmap_min_intron_support,
            lexicmap_max_per_run=args.lexicmap_max_per_run,
            evidence_weight=args.evidence_weight,
            kingdom=args.kingdom, genetic_code=args.genetic_code,
            min_cds_len=args.min_cds_len,
            ablate=args.ablate,
            coding_threshold=args.coding_threshold,
            boundary_threshold=args.boundary_threshold,
            domain_threshold=args.domain_threshold,
            conf_tau=args.conf_tau, anc_tau=args.anc_tau,
            pool_weighting=args.pool_weighting,
            min_intron=args.min_intron, max_intron=args.max_intron,
            tracks_only=args.tracks_only,
            refiner_path=args.refiner, no_refiner=args.no_refiner,
            verbose=not args.quiet)
    elif args.cmd == "profile":
        from .profile import run_profile
        run_profile(
            model_path=args.model, inputs=args.inputs,
            out_prefix=args.out, mode=args.mode, reads2=args.reads2,
            window=args.window, stride=args.stride,
            batch_size=args.batch_size, device=args.device,
            flat_prior_tau=args.flat_prior_tau,
            conf_tau=args.conf_tau, anc_tau=args.anc_tau,
            pool_weighting=args.pool_weighting,
            cluster_k=args.cluster_k,
            cluster_min_shared=args.cluster_min_shared,
            cluster_max_kmer_freq=args.cluster_max_kmer_freq,
            cluster_max_reads=args.cluster_max_reads,
            min_overlap=args.min_overlap,
            pack_below=args.pack_below,
            pool_reads=args.pool_reads,
            domain_threshold=args.domain_threshold,
            host_filter=args.host_filter,
            host_min_contain=args.host_min_contain,
            read_block=args.read_block,
            verbose=not args.quiet)
    elif args.cmd == "screen":
        from .screen import run_screen
        run_screen(
            model_path=args.model, inputs=args.inputs,
            out_prefix=args.out, panel=args.panel,
            extra_targets=[t for t in args.targets.split(",") if t],
            include_opportunists=args.include_opportunists,
            mode=args.mode, reads2=args.reads2,
            window=args.window, stride=args.stride,
            batch_size=args.batch_size, device=args.device,
            flat_prior_tau=args.flat_prior_tau,
            anc_tau=args.anc_tau,
            cluster_k=args.cluster_k,
            cluster_min_shared=args.cluster_min_shared,
            cluster_max_kmer_freq=args.cluster_max_kmer_freq,
            cluster_max_reads=args.cluster_max_reads,
            min_overlap=args.min_overlap,
            pack_below=args.pack_below,
            pool_reads=args.pool_reads,
            host_filter=args.host_filter,
            read_block=args.read_block,
            host_min_contain=args.host_min_contain,
            unit_conf_tau=args.unit_conf_tau,
            margin_tau=args.margin_tau,
            novel_conf_tau=args.novel_conf_tau,
            ood_tau=args.ood_tau,
            min_confirm_units=args.min_confirm_units,
            min_confirm_bp=args.min_confirm_bp,
            min_confirm_contig_bp=args.min_confirm_contig_bp,
            putative_conf_tau=args.putative_conf_tau,
            putative_margin_tau=args.putative_margin_tau,
            min_k3_entropy=args.min_k3_entropy,
            max_repeat_frac=args.max_repeat_frac,
            max_evidence_seqs=args.max_evidence_seqs,
            domain_threshold=args.domain_threshold,
            verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
