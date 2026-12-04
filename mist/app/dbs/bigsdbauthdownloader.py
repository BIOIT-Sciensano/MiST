import shutil
import sys
import tempfile
from importlib.resources import files
from pathlib import Path
from typing import Any, Optional

from furl import furl

from mist.app.dbs.basedownloader import BaseDownloader
from mist.app.loggers.logger import logger
from mist.app.utils import restutils, sequenceutils
from mist.app.utils.command import Command


class BIGSDbAuthDownloader(BaseDownloader):
    """
    Downloader for BIGSdb databases with authentication.
    """

    DOWNLOADER_KEY = 'bigsdb_auth'
    DEFAULT_TIMEOUT = 300

    def __init__(self, **kwargs: Any) -> None:
        """
        Initializes the downloader.
        :param kwargs: Keyword arguments
        :return: None
        """
        super().__init__()
        try:
            self._dir_tokens: Path = Path(kwargs['dir_tokens'])
            self._key_name: str = kwargs['key_name']
            self._site: str = kwargs['site']
        except KeyError as err:
            raise RuntimeError(f"Required argument {err} missing")
        if self._dir_tokens is None:
            raise ValueError("Token directory should be set")
        self._timeout: int = kwargs.get('timeout') or self.DEFAULT_TIMEOUT
        self._dir_tokens_work: Optional[Path] = None

    @property
    def path_script(self) -> str:
        """
        Returns the path to the downloader script
        :return: Path to the downloader script
        """
        return str(files('mist').joinpath('resources/pubmlst/download_bigsdb.py'))

    def _check_credentials(self, dir_keys: Path) -> None:
        """
        Checks if the required credentials are present.
        :param dir_keys: Path to the directory containing the credentials.
        :return: None
        """
        if not dir_keys.exists():
            raise FileNotFoundError(f'Directory does not exist: {dir_keys}')

    def _retrieve_page(self, url: str, path_out: Path) -> Path:
        """
        Downloads a page using OAuth.
        The script is called without a shell, so the (server-provided) URL and paths are never interpreted by a shell.
        Output is written to a temporary file that is only moved to the output path if the download succeeded.
        :param url: URL to the page
        :param path_out: Output path
        :return: Output path
        """
        if self._dir_tokens_work is None:
            raise RuntimeError('Token directory not initialized')
        cmd = [
            sys.executable,
            self.path_script,
            '--key_name',
            self._key_name,
            '--site',
            self._site,
            '--url',
            url,
            '--token_dir',
            str(self._dir_tokens_work.absolute()),
            '--cron',
        ]
        command = Command(cmd)
        path_partial = path_out.with_name(f'{path_out.name}.part')
        try:
            with path_partial.open('w') as handle:
                command.run(self.dir_out, timeout=self._timeout, stdout_handle=handle)
            if not command.exit_code == 0:
                raise RuntimeError(f'Error retrieving: {url}\n{command.stderr}')
            path_partial.replace(path_out)
        finally:
            path_partial.unlink(missing_ok=True)
        return path_out

    def _download_fasta_files(self, metadata: dict[str, Any]) -> list[Path]:
        """
        Downloads the scheme FASTA files.
        :param metadata: Scheme metadata
        :return: List of FASTA paths
        """
        paths_fasta = []
        for href_locus in metadata['loci']:
            locus = furl(href_locus).path.segments[-1]
            url_fasta = str(furl(href_locus).add(path='alleles_fasta'))
            path_fasta = self._retrieve_page(url_fasta, self.dir_out / f'{locus}.fasta')
            paths_fasta.append(path_fasta)
            logger.info(f'Downloaded {path_fasta.name} ({sequenceutils.count_sequences(path_fasta):,} sequences)')
        return paths_fasta

    def _download(self, url: str, dir_out: Path, include_profiles: bool = False) -> None:
        """
        Downloads the target scheme.
        :param url: Scheme URL
        :param dir_out: Output directory
        :param include_profiles: Include profiles
        :return: None
        """
        # Download the scheme metadata
        metadata = restutils.retrieve_page_data(url).json()
        logger.info(f"Metadata received: {metadata['locus_count']:,} loci")
        if 'lincodes' in metadata:
            self._extra_db_info['lincodes'] = metadata['lincodes']

        # Work on a copy of the tokens (to avoid overwriting the original files), stored in a private temporary dir
        with tempfile.TemporaryDirectory(prefix='mist_tokens_') as dir_tokens_temp:
            self._dir_tokens_work = Path(dir_tokens_temp)
            self._dir_tokens_work.chmod(0o700)
            for p_file in self._dir_tokens.iterdir():
                if p_file.is_file():
                    shutil.copyfile(p_file, self._dir_tokens_work / p_file.name)
            logger.info(f"Tokens copied to: {self._dir_tokens_work}")
            try:
                # Download FASTA files
                paths_fasta = self._download_fasta_files(metadata)

                # Download profiles
                if include_profiles:
                    href_profiles = str(furl(url).add(path='profiles_csv'))
                    self._retrieve_page(href_profiles, self.dir_out / 'profiles.tsv')
                    logger.info('Profiles downloaded')
            finally:
                self._dir_tokens_work = None

        # Create a TXT file with all FASTA files
        self.create_fasta_list(paths_fasta)
        logger.info('Scheme downloaded successfully')
