import sys
import unittest
from pathlib import Path

from mist.app.loggers.logger import initialize_logging
from mist.app.utils import testingutils
from mist.app.utils.command import Command


class TestCommand(unittest.TestCase):
    """
    Tests for the command execution.
    """

    def test_string_uses_shell(self) -> None:
        """
        Tests that a string command is executed through a shell.
        :return: None
        """
        with testingutils.get_temp_dir() as dir_temp:
            command = Command('echo hello > out.txt && cat out.txt')
            command.run(Path(dir_temp))
            self.assertEqual(command.exit_code, 0)
            self.assertEqual(command.stdout.strip(), 'hello')

    def test_list_without_shell(self) -> None:
        """
        Tests that a list command is executed without shell interpretation of the arguments.
        :return: None
        """
        with testingutils.get_temp_dir() as dir_temp:
            arg = '$(touch pwned); > out.txt'
            command = Command([sys.executable, '-c', 'import sys; print(sys.argv[1])', arg])
            command.run(Path(dir_temp))
            self.assertEqual(command.exit_code, 0)
            self.assertEqual(command.stdout.strip(), arg)
            self.assertEqual(list(Path(dir_temp).iterdir()), [])

    def test_stdout_handle(self) -> None:
        """
        Tests that stdout can be written directly to a file instead of being captured.
        :return: None
        """
        with testingutils.get_temp_dir() as dir_temp:
            path_out = Path(dir_temp) / 'out.txt'
            command = Command([sys.executable, '-c', 'print("hello")'])
            with path_out.open('w') as handle:
                command.run(Path(dir_temp), stdout_handle=handle)
            self.assertEqual(command.exit_code, 0)
            self.assertEqual(command.stdout, '')
            self.assertEqual(path_out.read_text().strip(), 'hello')


if __name__ == '__main__':
    initialize_logging()
    unittest.main()
