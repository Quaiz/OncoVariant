#!/usr/bin/env python
"""Unit tests for OncoVariant core genomic utilities and configuration."""
import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))

import config as cfg_loader
import genomics_utils as utils


class _DummyFasta:
    """In-memory mock FASTA sequence for deterministic SNP & Indel tests."""
    def __init__(self, seq: str):
        self._data = {"17": seq}

    def __contains__(self, key):
        return key in self._data

    def __getitem__(self, key):
        return self._data[key]


class TestOncoVariantCore(unittest.TestCase):
    def test_config_resolves_project_root(self):
        cfg = cfg_loader.load_config("configs/config.yaml")
        self.assertEqual(Path(cfg.paths.base_dir).resolve(), PROJECT_ROOT.resolve())

    def test_reverse_complement(self):
        self.assertEqual(utils.reverse_complement("ACGTN"), "NACGT")
        self.assertEqual(utils.reverse_complement("AATTCCGG"), "CCGGAATT")

    def test_fixed_window_snp_and_indels_exact_length(self):
        # 1000bp synthetic chromosome
        chrom_seq = ("ACGT" * 250)
        fasta = _DummyFasta(chrom_seq)

        # SNP (1bp -> 1bp)
        r_snp, a_snp = utils.get_fixed_window_sequences(fasta, "chr17", 500, "T", "G", window_size=510)
        self.assertEqual(len(r_snp), 510)
        self.assertEqual(len(a_snp), 510)
        self.assertNotEqual(r_snp, a_snp)

        # Deletion (4bp -> 1bp) must NOT mismatch lengths
        r_del, a_del = utils.get_fixed_window_sequences(fasta, "17", 500, "TACG", "T", window_size=510)
        self.assertEqual(len(r_del), 510)
        self.assertEqual(len(a_del), 510)
        self.assertNotEqual(r_del, a_del)

        # Insertion (1bp -> 5bp) must NOT mismatch lengths
        r_ins, a_ins = utils.get_fixed_window_sequences(fasta, "17", 500, "T", "TGGCC", window_size=510)
        self.assertEqual(len(r_ins), 510)
        self.assertEqual(len(a_ins), 510)
        self.assertNotEqual(r_ins, a_ins)

        # Minus strand reverse complement symmetry
        r_neg, a_neg = utils.get_fixed_window_sequences(fasta, "17", 500, "T", "G", strand="-", window_size=510)
        self.assertEqual(r_neg, utils.reverse_complement(r_snp))
        self.assertEqual(a_neg, utils.reverse_complement(a_snp))

    def test_parse_gt_alleles(self):
        self.assertEqual(utils.parse_gt_alleles("0/1"), [0, 1])
        self.assertEqual(utils.parse_gt_alleles("1|1"), [1, 1])
        self.assertEqual(utils.parse_gt_alleles("0/0"), [0, 0])
        self.assertEqual(utils.parse_gt_alleles("./."), [0, 0])
        self.assertEqual(utils.parse_gt_alleles("1"), [1, 1])

    def test_clean_and_parse_phenotypes(self):
        raw = "Li-Fraumeni syndrome|not provided|see cases|12 conditions|Breast cancer"
        parsed = utils.clean_and_parse_phenotypes(raw)
        self.assertTrue(any("Li-Fraumeni" in p for p in parsed))
        self.assertFalse(any("not provided" in p.lower() for p in parsed))
        self.assertFalse(any("12 conditions" in p.lower() for p in parsed))


if __name__ == "__main__":
    unittest.main()
