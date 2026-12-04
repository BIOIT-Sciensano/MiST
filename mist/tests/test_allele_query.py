import json
import unittest
from importlib.resources import files
from pathlib import Path

import pandas as pd
from Bio import SeqIO

from mist.app import NAME_ALLELE_HASHES, NAME_REPR_INFO, model
from mist.app.query.allelequeryminimap import AlleleQueryMinimap2, MultiStrategy
from mist.app.query.seqholder import SeqHolder
from mist.app.utils import dbutils, sequenceutils, testingutils
from mist.scripts.mistindex import MistIndex


class TestAlleleQuery(unittest.TestCase):
    """
    Tests the allele calling method.
    """

    @staticmethod
    def get_expected_tag(allele_result: str | model.Tag) -> model.Tag:
        """
        Returns the expected tag for the given allele result.
        :param allele_result: Allele result
        :return: Expected tag
        """
        if isinstance(allele_result, model.Tag):
            return allele_result
        if allele_result == model.ALLELE_MISSING:
            return model.Tag.ABSENT
        if allele_result.startswith('*'):
            return model.Tag.NOVEL
        if '__' in allele_result:
            return model.Tag.MULTI
        return model.Tag.EXACT

    def setUp(self) -> None:
        """
        Sets up a temporary directory and builds a database there before each test.
        :return: None
        """
        paths_fasta = [
            Path(str(files('mist').joinpath('resources/testdata/NEIS0140-subset.fasta'))),
            Path(str(files('mist').joinpath('resources/testdata/NEIS0159-subset.fasta'))),
        ]
        self.dir_temp = testingutils.get_temp_dir()
        self.db_path = Path(self.dir_temp.name)

        # Build the index once for each test
        mist_idx = MistIndex(paths_fasta=paths_fasta, path_profiles=None)
        mist_idx.create_index(dir_out=self.db_path, threads=4)

    def tearDown(self) -> None:
        """
        Clean up the temporary directory after the test.
        :return: None
        """
        self.dir_temp.cleanup()

    def test_perfect_matches(self) -> None:
        """
        Tests allele calling with perfect matches for both loci.
        :return: None
        """
        caller = AlleleQueryMinimap2(dir_db=self.db_path)
        path_fasta = Path(str(files('mist').joinpath('resources/testdata/query-perfect_hits.fasta')))
        allele_by_locus = {'NEIS0140-subset': '10', 'NEIS0159-subset': '67'}
        result_by_locus = caller.query(path_fasta=path_fasta)
        for locus, res in result_by_locus.items():
            self.assertIn(model.Tag.EXACT, res.tags, f"No exact match for {locus}")
            self.assertEqual(res.allele_str, allele_by_locus[locus], f"Wrong allele for {locus}")

    def test_novel_allele(self) -> None:
        """
        Tests allele calling with a novel allele.
        :return: None
        """
        caller = AlleleQueryMinimap2(dir_db=self.db_path)
        path_fasta = Path(str(files('mist').joinpath('resources/testdata/query-novel.fasta')))
        allele_by_locus = {'NEIS0140-subset': '*dd0d', 'NEIS0159-subset': model.ALLELE_MISSING}
        result_by_locus = caller.query(path_fasta=path_fasta)
        for locus, res in result_by_locus.items():
            expected_tag = TestAlleleQuery.get_expected_tag(allele_by_locus[locus])
            self.assertIn(expected_tag, res.tags, f"No exact match for {locus}")
            self.assertEqual(res.allele_str, allele_by_locus[locus], f"Wrong allele for {locus}")

    def test_novel_allele_rc(self) -> None:
        """
        Tests allele calling with a novel allele on the reverse strand.
        :return: None
        """
        caller = AlleleQueryMinimap2(dir_db=self.db_path)
        path_fasta = Path(str(files('mist').joinpath('resources/testdata/query-novel_rc.fasta')))
        allele_by_locus = {'NEIS0140-subset': '*dd0d', 'NEIS0159-subset': model.ALLELE_MISSING}
        result_by_locus = caller.query(path_fasta=path_fasta)
        for locus, res in result_by_locus.items():
            expected_tag = TestAlleleQuery.get_expected_tag(allele_by_locus[locus])
            self.assertIn(expected_tag, res.tags, f"No exact match for {locus}")
            self.assertEqual(res.allele_str, allele_by_locus[locus], f"Wrong allele for {locus}")

    def _extract_spurious_seed(self, seq_spurious: str | None, seq_locus: str) -> model.QueryResult:
        """
        Extracts the partial match for a short low-divergence alignment combined with a full-length alignment.
        :param seq_spurious: Sequence for the short alignment, None if it extends beyond the contig edge
        :param seq_locus: Sequence for the full-length alignment
        :return: Query result
        """
        length = len(seq_locus)
        seqs = [seq_locus] if seq_spurious is None else [seq_locus, seq_spurious]
        start = 10 * length if seq_spurious is None else 1
        caller = AlleleQueryMinimap2(dir_db=self.db_path)
        caller._seq_holder = SeqHolder(seqs=seqs)
        data_alignment = pd.DataFrame(
            {
                'query_name': [str(len(seqs) - 1), '0'],
                'query_start': [start, 1],
                'query_end': [start + length - 1, length],
                'sstrand': ['+', '+'],
                'sstart': [0, 0],
                'send': [length // 10, length],
                'slen': [length, length],
                'tag_dv': ['dv:f:0.0010', 'dv:f:0.0200'],
            }
        )
        return caller._extract_partial_match(data_alignment, 'NEIS0140-subset')

    def _get_novel_seq(self) -> str:
        """
        Returns the sequence of a novel allele.
        :return: Sequence
        """
        path_fasta = Path(str(files('mist').joinpath('resources/testdata/query-novel.fasta')))
        result_by_locus = AlleleQueryMinimap2(dir_db=self.db_path).query(path_fasta=path_fasta)
        return result_by_locus['NEIS0140-subset'].allele_results[0].sequence

    def test_novel_allele_spurious_seed(self) -> None:
        """
        Tests that a short spurious alignment with a lower divergence does not mask a novel allele.
        :return: None
        """
        seq_novel = self._get_novel_seq()
        for seq_spurious in ('A' * len(seq_novel), 'A' * 10):
            res = self._extract_spurious_seed(seq_spurious, seq_novel)
            self.assertEqual(res.tags, [model.Tag.NOVEL])
            self.assertEqual(res.allele_results[0].sequence, seq_novel)
            self.assertEqual(res.allele_results[0].alignment.seq_id, '0')

    def test_novel_allele_lowest_divergence(self) -> None:
        """
        Tests that the fallback is not used when the alignment with the lowest divergence is a novel allele.
        :return: None
        """
        seq_novel = self._get_novel_seq()
        seq_other = seq_novel[:-1] + ('A' if seq_novel[-1].upper() != 'A' else 'C')
        res = self._extract_spurious_seed(seq_novel, seq_other)
        self.assertEqual(res.tags, [model.Tag.NOVEL])
        self.assertEqual(res.allele_results[0].sequence, seq_novel)

    def test_novel_allele_edge(self) -> None:
        """
        Tests that the fallback is not used when the alignment with the lowest divergence is on a contig edge.
        :return: None
        """
        res = self._extract_spurious_seed(None, self._get_novel_seq())
        self.assertEqual(res.tags, [model.Tag.EDGE])

    def test_fallback_not_novel(self) -> None:
        """
        Tests that the initial result is kept when the fallback is not a novel allele.
        :return: None
        """
        length = len(self._get_novel_seq())
        res = self._extract_spurious_seed('A' * 10, 'C' * length)
        self.assertEqual(res.allele_str, model.ALLELE_MISSING)
        self.assertEqual(res.tags, [model.Tag.INDEL])

    def test_multi_hit(self) -> None:
        """
        Tests allele calling with multiple exact hits.
        :return: None
        """
        caller = AlleleQueryMinimap2(dir_db=self.db_path, multi_strategy=MultiStrategy.ALL)
        path_fasta = Path(str(files('mist').joinpath('resources/testdata/query-multi_hit.fasta')))
        allele_by_locus = {'NEIS0140-subset': '1__108', 'NEIS0159-subset': model.ALLELE_MISSING}
        result_by_locus = caller.query(path_fasta=path_fasta)
        for locus, res in result_by_locus.items():
            expected_tag = TestAlleleQuery.get_expected_tag(allele_by_locus[locus])
            self.assertIn(expected_tag, res.tags, f"No exact match for {locus}")
            self.assertEqual(res.allele_str, allele_by_locus[locus], f"Wrong allele for {locus}")

    def test_allele_hashes_exact(self) -> None:
        """
        Tests that the hashes of exact matches correspond to the allele hashes stored in the database.
        :return: None
        """
        for name in ('perfect_hits', 'multi_hit'):
            path_fasta = Path(str(files('mist').joinpath(f'resources/testdata/query-{name}.fasta')))
            caller = AlleleQueryMinimap2(dir_db=self.db_path, multi_strategy=MultiStrategy.ALL)
            result_by_locus = caller.query(path_fasta)
            for locus, res in result_by_locus.items():
                with open(self.db_path / locus / 'mist_db.json') as handle:
                    hash_by_allele = {allele: h for h, allele in json.load(handle)['hashes'].items()}
                for allele_res in res.allele_results:
                    self.assertEqual(allele_res.allele_hash, hash_by_allele[allele_res.allele], f'{name}: {locus}')

    def test_allele_hashes_novel(self) -> None:
        """
        Tests that novel alleles are hashed on their sequence, independent of the strand.
        :return: None
        """
        hashes = []
        for name in ('novel', 'novel_rc'):
            path_fasta = Path(str(files('mist').joinpath(f'resources/testdata/query-{name}.fasta')))
            res = AlleleQueryMinimap2(dir_db=self.db_path).query(path_fasta)['NEIS0140-subset']
            allele_res = res.allele_results[0]
            self.assertEqual(allele_res.allele_hash, sequenceutils.hash_sequence(allele_res.sequence))
            hashes.append(allele_res.allele_hash)
        self.assertEqual(hashes[0], hashes[1])

    def test_allele_hashes_exact_rc(self) -> None:
        """
        Tests that exact matches on the reverse strand report the hash stored in the database.
        :return: None
        """
        locus = 'NEIS0140-subset'
        with open(self.db_path / locus / 'mist_db.json') as handle:
            allele_by_hash = json.load(handle)['hashes']
        with open(self.db_path / locus / f'{locus}.fasta') as handle:
            seq = str(next(SeqIO.parse(handle, 'fasta')).seq)
        allele_hash = next(
            h for h in (sequenceutils.hash_sequence(seq), sequenceutils.hash_sequence(seq, True)) if h in allele_by_hash
        )
        for seq_query in (seq, sequenceutils.rev_complement(seq)):
            path_fasta = self.db_path / 'query.fasta'
            path_fasta.write_text(f'>contig\n{seq_query}\n')
            res = AlleleQueryMinimap2(dir_db=self.db_path).query(path_fasta)[locus]
            self.assertEqual(res.allele_str, allele_by_hash[allele_hash])
            self.assertEqual(res.allele_results[0].allele_hash, allele_hash)

    def test_allele_hashes_file(self) -> None:
        """
        Tests that the results are identical with and without the allele hashes file (older databases).
        :return: None
        """
        self.assertTrue((self.db_path / NAME_ALLELE_HASHES).exists())
        names = ('perfect_hits', 'novel', 'multi_hit', 'edge', 'both_absent')
        paths_fasta = [Path(str(files('mist').joinpath(f'resources/testdata/query-{name}.fasta'))) for name in names]
        results = [AlleleQueryMinimap2(dir_db=self.db_path).query(path) for path in paths_fasta]
        (self.db_path / NAME_ALLELE_HASHES).unlink()
        results_fallback = [AlleleQueryMinimap2(dir_db=self.db_path).query(path) for path in paths_fasta]
        for name, res, res_fallback in zip(names, results, results_fallback):
            self.assertEqual(res, res_fallback, f'Results differ for {name}')

    def test_all_absent(self) -> None:
        """
        Tests allele calling with no hits.
        :return: None
        """
        caller = AlleleQueryMinimap2(dir_db=self.db_path, multi_strategy=MultiStrategy.ALL)
        path_fasta = Path(str(files('mist').joinpath('resources/testdata/query-both_absent.fasta')))
        allele_by_locus = {'NEIS0140-subset': model.ALLELE_MISSING, 'NEIS0159-subset': model.ALLELE_MISSING}
        result_by_locus = caller.query(path_fasta=path_fasta)
        for locus, res in result_by_locus.items():
            expected_tag = TestAlleleQuery.get_expected_tag(allele_by_locus[locus])
            self.assertIn(expected_tag, res.tags, f"No exact match for {locus}")
            self.assertEqual(res.allele_str, allele_by_locus[locus], f"Wrong allele for {locus}")

    def test_one_absent(self) -> None:
        """
        Tests allele calling with no hits.
        :return: None
        """
        caller = AlleleQueryMinimap2(dir_db=self.db_path, multi_strategy=MultiStrategy.ALL)
        path_fasta = Path(str(files('mist').joinpath('resources/testdata/query-one_absent.fasta')))
        allele_by_locus = {'NEIS0140-subset': model.ALLELE_MISSING, 'NEIS0159-subset': '42'}
        result_by_locus = caller.query(path_fasta=path_fasta)
        for locus, res in result_by_locus.items():
            expected_tag = TestAlleleQuery.get_expected_tag(allele_by_locus[locus])
            self.assertIn(expected_tag, res.tags, f"No exact match for {locus}")
            self.assertEqual(res.allele_str, allele_by_locus[locus], f"Wrong allele for {locus}")

    def test_edge(self) -> None:
        """
        Tests allele calling with a partial hit on a contig edge.
        :return: None
        """
        caller = AlleleQueryMinimap2(dir_db=self.db_path, multi_strategy=MultiStrategy.ALL)
        path_fasta = Path(str(files('mist').joinpath('resources/testdata/query-edge.fasta')))
        allele_by_locus = {'NEIS0140-subset': model.Tag.EDGE, 'NEIS0159-subset': model.ALLELE_MISSING}
        result_by_locus = caller.query(path_fasta=path_fasta)
        for locus, res in result_by_locus.items():
            expected_tag = TestAlleleQuery.get_expected_tag(allele_by_locus[locus])
            self.assertIn(expected_tag, res.tags, f"No exact match for {locus}")

    def test_threads(self) -> None:
        """
        Tests that the results do not depend on the number of threads.
        :return: None
        """
        for name in ('perfect_hits', 'novel', 'multi_hit', 'edge', 'both_absent'):
            path_fasta = Path(str(files('mist').joinpath(f'resources/testdata/query-{name}.fasta')))
            results = []
            for threads in (1, 2):
                results.append(AlleleQueryMinimap2(dir_db=self.db_path).query(path_fasta, threads=threads))
            self.assertEqual(results[0], results[1], f'Results differ for {name}')

    def test_min_mid_occ(self) -> None:
        """
        Tests that the minimizer occurrence cutoff scales with the largest nb. of representative alleles per locus.
        :return: None
        """
        caller = AlleleQueryMinimap2(dir_db=self.db_path)
        with open(self.db_path / 'loci_repr.fasta') as handle:
            loci = [dbutils.get_locus_from_id(line[1:].strip()) for line in handle if line.startswith('>')]
        nb_repr_max = max(loci.count(locus) for locus in set(loci))
        min_mid_occ_expected = max(
            AlleleQueryMinimap2.MIN_MID_OCC_DEFAULT, AlleleQueryMinimap2.MID_OCC_FACTOR * nb_repr_max
        )

        # Counts stored at index time
        self.assertTrue((self.db_path / NAME_REPR_INFO).exists())
        self.assertEqual(caller._get_min_mid_occ(), min_mid_occ_expected)

        # Fallback for databases created without the counts file
        (self.db_path / NAME_REPR_INFO).unlink()
        self.assertEqual(caller._get_min_mid_occ(), min_mid_occ_expected)


if __name__ == '__main__':
    unittest.main()
