"""
Shared test bootstrap (import this first in every test module).

- Puts the repository root on `sys.path`.
- Stubs the project's own dependencies (`_STUBBABLE`) when they are not installed, with MagicMock
  modules, so pure-logic code can be tested on a dev machine. Any other missing module raises
  ImportError as usual, so libraries that probe for optional packages keep working.
- Stops `load_dotenv()` from feeding a developer's `.env` into tests.
- Falls back to a fixed UTC+7 timezone when the OS has no tz database (Windows without tzdata).
- Redirects `user_profiles.json` to a temp file so tests never touch real memory data.

Run: python -m unittest discover -s tests -v
"""
import atexit
import importlib.abc
import importlib.machinery
import os
import shutil
import sys
import tempfile
from datetime import timedelta, timezone
from unittest.mock import MagicMock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
_LOCAL_MODULES = {os.path.splitext(f)[0] for f in os.listdir(REPO_ROOT) if f.endswith(".py")}


# Top-level import names of the third-party packages the project imports. Add new ones here.
_STUBBABLE = frozenset({
    "PIL", "aiohttp", "cv2", "davey", "ddgs", "discord", "docx", "dotenv", "huggingface_hub",
    "numpy", "onnxruntime", "openpyxl", "psutil", "pypdf", "pythainlp", "pythaitts", "requests",
    "simpleeval", "soundfile", "speech_recognition", "trafilatura", "youtube_transcript_api",
})


class _MissingPackageStubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] not in _STUBBABLE:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            try:
                if finder.find_spec(name, path, target) is not None:
                    return None
            except Exception:
                continue
        return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        mod = MagicMock(name=spec.name)
        mod.__path__ = []
        mod.__spec__ = spec
        if spec.name == "discord":
            class _StubDiscordUiBase:
                def __init_subclass__(cls, **kwargs):
                    super().__init_subclass__()

                def __init__(self, *args, **kwargs):
                    pass

                def add_item(self, *args, **kwargs):
                    pass

            mod.ui.View = _StubDiscordUiBase
            mod.ui.Modal = _StubDiscordUiBase
            mod.ui.Button = _StubDiscordUiBase
        return mod

    def exec_module(self, module):
        pass


# Compared by name: some tests load this file twice (`_support` and `tests._support`), and two
# finders would each see the other's spec and stub nothing.
if not any(type(f).__name__ == "_MissingPackageStubFinder" for f in sys.meta_path):
    sys.meta_path.insert(0, _MissingPackageStubFinder())

# bot.py imports this before ui_interactions, which uses `discord.ext` without importing it.
import discord.ext.commands  # noqa: E402,F401

try:
    import zoneinfo

    zoneinfo.ZoneInfo("Asia/Bangkok")
except Exception:
    import zoneinfo

    _FIXED_TZ = timezone(timedelta(hours=7))
    zoneinfo.ZoneInfo = lambda key: _FIXED_TZ

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ.setdefault("OWNER_USER_ID", "111")

import user_memory  # noqa: E402

_TMP_PROFILE_DIR = tempfile.mkdtemp(prefix="yk_tests_")
atexit.register(shutil.rmtree, _TMP_PROFILE_DIR, ignore_errors=True)
user_memory.USER_PROFILES_FILE = os.path.join(_TMP_PROFILE_DIR, "user_profiles.json")


def is_stubbed(module_name: str) -> bool:
    return isinstance(sys.modules.get(module_name), MagicMock)


class NoPersistence:
    """Context manager that turns profile saves/backups into no-ops and starts from empty profiles."""

    def __enter__(self):
        from unittest.mock import patch

        async def _noop(*args, **kwargs):
            return None

        self._patches = [
            patch.object(user_memory, "save_user_profiles_local_async", _noop),
            patch.object(user_memory, "backup_user_profiles_to_discord", _noop),
            patch.object(user_memory, "save_user_profiles_local", lambda: None),
        ]
        for p in self._patches:
            p.start()
        user_memory.user_profiles.clear()
        return self

    def __exit__(self, *exc):
        for p in self._patches:
            p.stop()
        user_memory.user_profiles.clear()
        return False
