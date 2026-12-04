import dataclasses
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from mist.app import NAME_DB_INFO, model
from mist.app.loggers.logger import logger
from mist.app.model import CustomEncoder
from mist.app.query.allelequeryminimap import AlleleQueryMinimap2, MultiStrategy
from mist.app.query.profileindex import ProfileIndex
from mist.app.query.profilequery import ProfileQuery
from mist.app.utils.dependencies import check_dependencies
from mist.version import __version__


class MistCaller:
    """
    Main class to call alleles.
    """

    def __init__(
        self,
        dir_db: Path,
        multi: str,
        loci: list[str] | None = None,
        keep_minimap2: bool = False,
        export_novel: bool = False,
        min_id_novel: int = 99,
    ) -> None:
        """
        Initializes a query.
        :param dir_db: Database directory
        :param multi: Multi-hit strategy
        :param loci: Restrict typing to these loci
        :param keep_minimap2: Keep Minimap2 output
        :param export_novel: If True, novel alleles are exported in FASTA format
        :param min_id_novel: Minimum sequence identity for novel alleles
        :return: None
        """
        check_dependencies(['minimap2'])
        self._dir_db = dir_db
        self._multi = multi
        self._loci = loci
        self._keep_minimap2 = keep_minimap2
        self._export_novel = export_novel
        self._min_id_novel = min_id_novel

    @staticmethod
    def _get_allele_hash_str(res: model.QueryResult) -> str:
        """
        Returns the allele hash(es) matching the reported allele string (multiple hashes are separated by '__').
        :param res: Query result
        :return: Allele hash string
        """
        if len(res.allele_results) == 0:
            return model.ALLELE_MISSING
        hash_by_allele = {r.allele: r.allele_hash for r in res.allele_results}
        return '__'.join(hash_by_allele[allele] or '-' for allele in res.allele_str.split('__'))

    def _results_to_df(self, result_by_locus: dict[str, model.QueryResult]) -> pd.DataFrame:
        """
         Converts the typing results into a dataframe.
        :param result_by_locus: Results by locus.
        :return: DataFrame
        """
        data_out = pd.DataFrame(
            [
                {
                    # Main result
                    'locus': locus,
                    'allele': res.allele_str,
                    'allele_hash': self._get_allele_hash_str(res),
                    'length': ';'.join(str(x.length) for x in res.allele_results)
                    if len(res.allele_results) > 0
                    else '-',
                    # Location in genome
                    'contig': ';'.join(x.alignment.seq_id for x in res.allele_results)
                    if len(res.allele_results) > 0
                    else '-',
                    'start': ';'.join(str(x.alignment.start) for x in res.allele_results)
                    if len(res.allele_results) > 0
                    else '-',
                    'end': ';'.join(str(x.alignment.end) for x in res.allele_results)
                    if len(res.allele_results) > 0
                    else '-',
                    'strand': ';'.join(str(x.alignment.strand) for x in res.allele_results)
                    if len(res.allele_results) > 0
                    else '-',
                    # Novel alleles
                    'is_novel': model.Tag.NOVEL in res.tags,
                    'closest_alleles': ';'.join(res.allele_results[0].closest_alleles)
                    if model.Tag.NOVEL in res.tags
                    else '-',
                    # Additional tags
                    'tags': ';'.join(t.value for t in res.tags) if len(res.tags) > 0 else '-',
                }
                for locus, res in result_by_locus.items()
            ]
        )

        # noinspection PyTypeChecker,PyUnresolvedReferences
        nb_detected = (data_out['allele'] != '-').sum()
        nb_novel = data_out['is_novel'].sum()
        logger.info(
            f"Detected {nb_detected}/{len(data_out)} loci ({100 * nb_detected / len(data_out):.2f}%), "
            f"including {nb_novel:,} (potential) novel alleles"
        )
        return data_out

    def _export_novel_allele_seqs(
        self, data_results: pd.DataFrame, res_by_locus: dict[str, model.QueryResult], dir_out: Path
    ) -> None:
        """
        Exports the novel allele sequences.
        :param data_results: DataFrame with typing results
        :param res_by_locus: Results by locus
        :param dir_out: Output directory
        :return: None
        """
        for locus in data_results[data_results['is_novel']]['locus']:
            dir_novel_alleles = dir_out / 'novel_alleles'
            dir_novel_alleles.mkdir(parents=True, exist_ok=True)
            allele_id = res_by_locus[locus].allele_str.replace('*', '')
            with open(dir_novel_alleles / f'{locus}-{allele_id}.fasta', 'w') as handle:
                SeqIO.write(
                    SeqRecord(
                        id=f'{locus}_{allele_id}',
                        description=f"closest_match={','.join(res_by_locus[locus].allele_results[0].closest_alleles)}",
                        seq=Seq(res_by_locus[locus].allele_results[0].sequence),
                    ),
                    handle,
                    'fasta',
                )

    def _query_profiles(self, result_by_locus: dict[str, model.QueryResult]) -> tuple[list[model.Profile], int | None]:
        """
        Queries the ST profiles matching the detected alleles. Prefers a prebuilt `ProfileIndex` (see `mist index
        --build-profile-index`) over scanning `profiles.tsv` directly when one is present - only worth building
        for very large schemes, so most databases fall back to the plain TSV scan.
        :param result_by_locus: Detected allele(s) by locus
        :return: Matching profile(s), and nb. of matching loci (None if this database has no profiles at all)
        """
        dir_profile_index = self._dir_db / 'profile_index'
        if dir_profile_index.exists():
            profiles, nb_matches = ProfileIndex(dir_index=dir_profile_index).query(result_by_locus)
        elif (self._dir_db / 'profiles.tsv').exists():
            loci = self._loci if self._loci is not None else list(result_by_locus.keys())
            profiles, nb_matches = ProfileQuery(self._dir_db / 'profiles.tsv', loci=loci).query(result_by_locus)
        else:
            return [], None

        if len(profiles) > 1:
            logger.warning("Multiple equivalent matching STs detected")
        return profiles, nb_matches

    def call_alleles(
        self, path_fasta: Path, out_json: Path, out_dir: Path, out_tsv: Path, sample_id: str | None, threads: int
    ) -> None:
        """
        Calls the alleles from the input FASTA file.
        :param path_fasta: Input FASTA path
        :param out_json: JSON output path
        :param out_dir: Output directory
        :param out_tsv: Output TSV path
        :param sample_id: Sample id to include in the output file(s)
        :param threads: Number of threads
        :return: None
        """
        allele_query = AlleleQueryMinimap2(
            dir_db=self._dir_db,
            dir_out=out_dir,
            multi_strategy=MultiStrategy(self._multi),
            min_id_novel=self._min_id_novel,
            save_minimap2=self._keep_minimap2,
        )
        result_by_locus = allele_query.query(path_fasta, loci=self._loci, threads=threads)

        # Create DataFrame to calculate statistics
        data_results = self._results_to_df(result_by_locus)

        # Query the profiles
        profiles, nb_matches = self._query_profiles(result_by_locus)
        if nb_matches is not None:
            pct_match = 100 * nb_matches / len(result_by_locus)
            logger.info(f"Matching ST(s): {', '.join([p.name for p in profiles])} ({pct_match:.2f}% match)")
        else:
            pct_match = None

        # Create output files
        self._export_json(
            result_by_locus,
            path_in=path_fasta,
            path_out=out_json,
            profiles=profiles,
            nb_matches=nb_matches,
            pct_match=pct_match,
            sample_id=sample_id,
        )
        if self._export_novel and data_results['is_novel'].sum() > 0:
            logger.info("Exporting novel allele sequences")
            self._export_novel_allele_seqs(data_results, result_by_locus, out_dir)

        # Export TSV output
        if out_tsv is not None:
            with open(out_tsv, 'w') as handle:
                if sample_id is not None:
                    handle.write(f"#sample_id:{sample_id}\n")
                data_results.to_csv(handle, sep='\t', index=False)

    def _export_json(
        self,
        results_by_locus: dict[str, model.QueryResult],
        path_in: Path,
        path_out: Path,
        profiles: list[model.Profile],
        nb_matches: int | None,
        pct_match: float | None,
        sample_id: str | None,
    ) -> None:
        """
        Exports the results in JSON format.
        :param results_by_locus: Result(s) by locus
        :param path_in: Input FASTA path
        :param path_out: Output path
        :param profiles: Detected profile(s)
        :param nb_matches: Number of matching loci
        :param pct_match: Percent match for the profile
        :param sample_id: Sample id
        :return: None
        """
        # Parse the database information (if available)
        path_db_info = self._dir_db / NAME_DB_INFO
        if path_db_info.exists():
            with path_db_info.open() as handle:
                data_db = json.load(handle)
        else:
            data_db = None

        with open(path_out, 'w') as handle:
            json.dump(
                {
                    'alleles': {locus: dataclasses.asdict(res) for locus, res in results_by_locus.items()},
                    'profiles': [
                        {**dataclasses.asdict(p), 'pct_match': pct_match, 'nb_matches': nb_matches} for p in profiles
                    ]
                    if len(profiles) > 0
                    else None,
                    'metadata': {
                        'timestamp': datetime.now().isoformat(),
                        'tool_version': __version__,
                        'db': data_db if data_db else 'n/a',
                        'input': {'path': str(path_in), 'sample_id': sample_id},
                    },
                },
                handle,
                indent=2,
                cls=CustomEncoder,
                sort_keys=True,
            )
        logger.info(f'Output stored in: {path_out}')
