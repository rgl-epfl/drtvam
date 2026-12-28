"""Messages in the terminal. They are colored, except if the output is written to a file or if `NO_COLOR` is set."""
import os
import sys

_CODES = {'yellow': '33', 'red': '1;31', 'green': '32'}


def use_colors():
    # See https://no-color.org and https://force-color.org
    if os.environ.get('NO_COLOR'):
        return False
    if os.environ.get('FORCE_COLOR'):
        return True
    return hasattr(sys.stdout, 'isatty') and sys.stdout.isatty() and os.environ.get('TERM') != 'dumb'


def colored(text, color):
    if not use_colors():
        return text
    if os.name == 'nt':
        # Enables the colors in the terminal of Windows
        os.system('')
    return f"\033[{_CODES[color]}m{text}\033[0m"


def warn(text):
    print(colored(f"Warning: {text}", 'yellow'), flush=True)


def show_warning(message, category, filename, lineno, file=None, line=None):
    """Replacement for `warnings.showwarning`, which does not print a line of the code"""
    warn(str(message))
