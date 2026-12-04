import json
from collections import Counter
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from mist.app import NAME_ALLELE_HASHES, NAME_REPR_INFO, model
from mist.app.loggers.logger import logger
from mist.app.query import bestmatching
from mist.app.query.bestmatching import InvalidLengthException
from mist.app.query.seqholder import SeqHolder
from mist.app.utils import (
    dbutils,
    minimap2utils,
    sequenceutils,
    unique_preserve_order,
)


class MultiStrategy(Enum):
    """
    Strategy to handle multiple perfect hits.
    """

    ALL = 'all'
    FIRST = 'first'
    LONGEST = 'longest'


def merge_results(results: list[model.AlleleResult], multi: str) -> str:
    """
    Merges allele results into a single allele string.
    :param results: Results
    :param multi: Multi-hit strategy
    :return: Allele string
    """
    if len(results) == 0:
        return '-'
    if len(results) == 1:
        return results[0].allele
    multi_hit_strategy = MultiStrategy(multi)
    if multi_hit_strategy == MultiStrategy.ALL:
        unique_alleles = unique_preserve_order([r.allele for r in results])
        return '__'.join(unique_alleles)
    elif multi_hit_strategy == MultiStrategy.LONGEST:
        max_length = max(res.alignment.length for res in results)
        unique_alleles = unique_preserve_order([r.allele for r in results if r.alignment.length == max_length])
        return '__'.join(unique_alleles)
    else:
        raise ValueError(f'Invalid multi-hit strategy: {multi}')


class AlleleQueryMinimap2:
    """
    Queries alleles using Minimap2.
    """

    # Minimap2 default lower bound for the minimizer occurrence cutoff
    MIN_MID_OCC_DEFAULT = 10

    # Factor applied to the largest nb. of representative alleles per locus to obtain the occurrence cutoff
    MID_OCC_FACTOR = 2

    # Nb. of rows parsed at once from the allele hashes file
    CHUNK_SIZE_HASHES = 500_000

    def __init__(
        self,
        dir_db: Path,
        dir_out: Optional[Path] = None,
        multi_strategy: MultiStrategy = MultiStrategy.LONGEST,
        min_id_novel: int = 99,
        save_minimap2: bool = False,
    ) -> None:
        """
        Initializes this class.
        :param dir_db: Path to the database
        :param dir_out: Output directory to store BLAST output (optional)
        :param multi_strategy: Strategy to handle multiple perfect hits
        :param min_id_novel: Minimum % identity for novel alleles
        :param save_minimap2: If True, the Minimap2 output is stored
        :return: None
        """
        self._dir_db = dir_db
        self._dir_out = dir_out
        self._multi_strategy = multi_strategy
        self._min_id_novel = min_id_novel
        self._seq_holder: SeqHolder | None = None
        self._save_minimap2 = save_minimap2

    @staticmethod
    def _add_query_coords(data_mm2: pd.DataFrame) -> None:
        """
        Adds the coordinates of the full-length target sequence in the input assembly, by extending the alignment with
        the unaligned parts of the representative allele.
        :param data_mm2: Minimap2 alignment data (updated in place)
        :return: None
        """
        is_plus = data_mm2['sstrand'].isin(['plus', '+'])
        overhang_left = data_mm2['sstart']
        overhang_right = data_mm2['slen'] - data_mm2['send']
        data_mm2['query_name'] = data_mm2['qseqid']
        data_mm2['query_start'] = data_mm2['qstart'] + 1 - overhang_left.where(is_plus, overhang_right)
        data_mm2['query_end'] = data_mm2['qend'] + overhang_right.where(is_plus, overhang_left)

    def _load_allele_hashes(self, loci: list[str], hashes: set[str]) -> pd.DataFrame:
        """
        Loads the database alleles matching any of the given hashes.
        :param loci: Loci to load (only used for databases without the allele hashes file)
        :param hashes: Hashes to retrieve
        :return: Alleles with columns: locus, allele, hash and order (sorts the alleles by position in the locus)
        """
        path_hashes = self._dir_db / NAME_ALLELE_HASHES
        if path_hashes.exists():
            chunks = pd.read_csv(path_hashes, sep='\t', dtype=str, chunksize=AlleleQueryMinimap2.CHUNK_SIZE_HASHES)
            data_db = pd.concat([chunk[chunk['hash'].isin(hashes)] for chunk in chunks])
            data_db['order'] = data_db.index
            return data_db

        # Databases created before the allele hashes file was introduced
        logger.debug(f'{NAME_ALLELE_HASHES} not found, parsing the hashes from the locus files')
        records = []
        for locus in loci:
            with open(self._dir_db / locus / 'mist_db.json') as handle:
                data_locus = json.load(handle)
            records.extend(
                (locus, allele, h, data_locus['alleles'][allele]['idx'])
                for h, allele in data_locus['hashes'].items()
                if h in hashes
            )
        return pd.DataFrame(records, columns=['locus', 'allele', 'hash', 'order'])

    def _extract_exact_matches(self, data_mm2: pd.DataFrame) -> pd.DataFrame:
        """
        Extracts the seed alignments that match an existing allele exactly (on either strand).
        :param data_mm2: Minimap2 alignment data
        :return: Exact matches with columns: locus, allele, hash (of the matching allele), order and the alignment
        """
        cols = ['locus', 'query_name', 'query_start', 'query_end', 'sstrand']
        data = data_mm2[cols].copy()
        data['seq'] = [
            self._seq_holder.get_seq(seq_id, start, end)
            for seq_id, start, end in data[['query_name', 'query_start', 'query_end']].itertuples(index=False, name=None)
        ]
        data = data[[bool(seq) for seq in data['seq']]].copy()
        for ori in ('fwd', 'rev'):
            hashes = [sequenceutils.hash_sequence(seq, rev_comp=ori == 'rev') for seq in data['seq']]
            data[f'hash_{ori}'] = pd.Series(hashes, index=data.index, dtype=object)

        # Match both orientations, the forward match has priority
        data_db = self._load_allele_hashes(
            loci=list(data['locus'].unique()), hashes=set(data['hash_fwd']) | set(data['hash_rev'])
        )
        match_by_ori = {
            ori: data[['locus', f'hash_{ori}']].merge(
                data_db, how='left', left_on=['locus', f'hash_{ori}'], right_on=['locus', 'hash']
            )
            for ori in ('fwd', 'rev')
        }
        is_fwd = match_by_ori['fwd']['allele'].notna().to_numpy()
        for col in ('allele', 'hash', 'order'):
            data[col] = np.where(is_fwd, match_by_ori['fwd'][col], match_by_ori['rev'][col])
        return data[data['allele'].notna()]

    def _extract_partial_match(self, df_alignment: pd.DataFrame, locus_name: str) -> model.QueryResult:
        """
        Checks for an imperfect match. The alignment with the lowest divergence is screened first. If this does not
        result in a novel allele, the alignment with the highest coverage-weighted identity is screened as a fallback.
        :param df_alignment: Minimap2 alignment data
        :param locus_name: Locus name
        :return: Match
        """
        divergence = df_alignment['tag_dv'].str.rsplit(':', n=1).str[-1].astype(float)
        idx_first = divergence.idxmin()
        result = self._screen_alignment(df_alignment.loc[idx_first], locus_name)
        if (model.Tag.NOVEL in result.tags) or (model.Tag.EDGE in result.tags):
            return result

        # Short spurious alignments can have a lower divergence than the actual locus
        coverage = (df_alignment['send'] - df_alignment['sstart']) / df_alignment['slen']
        idx_fallback = (coverage * (1 - divergence)).idxmax()
        if idx_fallback == idx_first:
            return result
        result_fallback = self._screen_alignment(df_alignment.loc[idx_fallback], locus_name)
        return result_fallback if model.Tag.NOVEL in result_fallback.tags else result

    def _screen_alignment(self, alignment: pd.Series, locus_name: str) -> model.QueryResult:
        """
        Checks if the region covered by the given alignment is an imperfect match.
        :param alignment: Minimap2 alignment
        :param locus_name: Locus name
        :return: Match
        """
        seq = self._seq_holder.get_seq(
            alignment['query_name'], alignment['query_start'], alignment['query_end'], alignment['sstrand']
        )
        if len(seq) == 0:
            # Allele coordinates extend beyond assembly boundaries —> likely contig edge
            return model.QueryResult(model.ALLELE_MISSING, [], tags=[model.Tag.EDGE])

        # Screen for imperfect matches
        try:
            seq_ids_closest = bestmatching.retrieve_best_matching(self._dir_db / locus_name, seq, self._min_id_novel)
        except InvalidLengthException:
            return model.QueryResult(model.ALLELE_MISSING, [], tags=[model.Tag.INDEL])

        # No imperfect hits to existing alleles found
        if len(seq_ids_closest) == 0:
            return model.QueryResult(model.ALLELE_MISSING, [], [])

        # Potential novel allele
        allele_hash = sequenceutils.hash_sequence(seq, rev_comp=False)
        allele_hash_shown = f'*{allele_hash[:4]}'
        return model.QueryResult(
            allele_str=allele_hash_shown,
            allele_results=[
                model.AlleleResult(
                    allele=allele_hash_shown,
                    alignment=model.Alignment(
                        seq_id=alignment['query_name'],
                        start=int(alignment['query_start']),
                        end=int(alignment['query_end']),
                        strand=alignment['sstrand'],
                    ),
                    length=len(seq),
                    sequence=seq,
                    closest_alleles=seq_ids_closest,
                    allele_hash=allele_hash,
                )
            ],
            tags=[model.Tag.NOVEL],
        )

    def _type_loci(self, data_mm2: pd.DataFrame) -> dict[str, model.QueryResult]:
        """
        Types the loci with seed alignments.
        :param data_mm2: Minimap2 alignment data
        :return: Results by locus
        """
        # Exact matches (sorted on the position of the allele in the locus FASTA file)
        data_exact = self._extract_exact_matches(data_mm2).sort_values('order', kind='stable')
        matches_by_locus: dict[str, list[model.AlleleResult]] = {}
        cols = ['locus', 'allele', 'query_name', 'query_start', 'query_end', 'sstrand', 'seq', 'hash']
        for locus, allele, seq_id, start, end, strand, seq, allele_hash in data_exact[cols].itertuples(
            index=False, name=None
        ):
            matches_by_locus.setdefault(str(locus), []).append(
                model.AlleleResult(
                    allele=allele,
                    alignment=model.Alignment(seq_id=seq_id, start=start, end=end, strand=strand),
                    length=len(seq),
                    allele_hash=allele_hash,
                )
            )
        results_by_locus = {
            locus: model.QueryResult(
                merge_results(matches, self._multi_strategy.value),
                allele_results=matches,
                tags=[model.Tag.MULTI] if len(matches) > 1 else [model.Tag.EXACT],
            )
            for locus, matches in matches_by_locus.items()
        }

        # Imperfect matches (only for the loci without exact matches)
        data_imperfect = data_mm2[~data_mm2['locus'].isin(list(results_by_locus))]
        for locus, data_locus in data_imperfect.groupby('locus'):
            logger.debug(f'Screening for imperfect hits for: {locus}')
            results_by_locus[str(locus)] = self._extract_partial_match(data_locus, str(locus))
        return results_by_locus

    def _get_min_mid_occ(self) -> int:
        """
        Returns the minimum minimizer occurrence cutoff for Minimap2. Minimizers occurring more often than the cutoff
        are ignored. Loci with many representatives (e.g., variable-length repeats) exceed the default and are missed.
        :return: Minimum occurrence cutoff
        """
        path_repr_info = self._dir_db / NAME_REPR_INFO
        if path_repr_info.exists():
            with path_repr_info.open() as handle:
                counts = Counter(json.load(handle)['nb_repr_by_locus'])
        else:
            logger.debug(f'{NAME_REPR_INFO} not found, counting the representative alleles')
            counts = dbutils.count_alleles_by_locus(self._dir_db / 'loci_repr.fasta')
        if len(counts) == 0:
            return AlleleQueryMinimap2.MIN_MID_OCC_DEFAULT
        locus, nb_repr = counts.most_common(1)[0]
        logger.debug(f'Largest nb. of representative alleles: {nb_repr:,} ({locus})')
        return max(AlleleQueryMinimap2.MIN_MID_OCC_DEFAULT, AlleleQueryMinimap2.MID_OCC_FACTOR * nb_repr)

    def query(self, path_fasta: Path, loci: list[str] | None = None, threads: int = 1) -> dict[str, model.QueryResult]:
        """
        Queries the database with the given FASTA file.
        :param path_fasta: Input FASTA file
        :param loci: List of target loci
        :param threads: Threads (number of threads to use)
        :return: Matching allele(s)
        """
        # Retrieve all loci
        with open(self._dir_db / 'loci.txt') as handle:
            all_loci = [l.strip() for l in handle]

        # Seed alignment (use the pre-built index if available)
        path_db = self._dir_db / 'loci_repr.fasta.mni'
        if not path_db.exists():
            logger.warning(f'Minimap2 index not found ({path_db.name}), indexing the representative alleles')
            path_db = self._dir_db / 'loci_repr.fasta'
        min_mid_occ = self._get_min_mid_occ()
        logger.info(f'Performing seed alignment with Minimap2 (min. occurrence cutoff: {min_mid_occ:,})')
        data_mm2 = minimap2utils.align(
            path_fasta, path_db, include_cigar=False, threads=threads, min_mid_occ=min_mid_occ
        )
        logger.info(f'{len(data_mm2):,} seed alignments')
        if self._save_minimap2:
            path_out = self._dir_out / 'minimap2_parsed.tsv'
            data_mm2.to_csv(path_out, sep='\t', index=False)
            logger.info(f'Saved minimap2 output to: {path_out}')

        # Check for empty results
        if len(data_mm2) == 0:
            logger.warning('No seed alignments found. Please verify that the correct scheme has been specified.')
            return {locus: model.QueryResult(model.ALLELE_MISSING, [], tags=[model.Tag.ABSENT]) for locus in all_loci}

        # Extract loci
        data_mm2['locus'] = data_mm2['sseqid'].map(dbutils.get_locus_from_id)
        nb_loci = len(data_mm2['locus'].unique())
        logger.info(f"{nb_loci:,}/{len(all_loci):,} loci aligned ({100 * nb_loci / len(all_loci):.2f}%)")

        # Calculate query string and remove duplicates
        AlleleQueryMinimap2._add_query_coords(data_mm2)
        data_mm2.drop_duplicates(['locus', 'query_name', 'query_start', 'query_end'], keep='first', inplace=True)
        logger.info(f'{len(data_mm2):,} seed alignments (without duplicates)')

        # Save the input sequence in memory
        self._seq_holder = SeqHolder(path_fasta)

        # Perform the querying
        if loci is not None:
            data_mm2 = data_mm2[data_mm2['locus'].isin(loci)]
        results_by_locus = self._type_loci(data_mm2)
        return {
            locus: results_by_locus.get(locus, model.QueryResult(model.ALLELE_MISSING, [], [model.Tag.ABSENT]))
            for locus in all_loci
        }
