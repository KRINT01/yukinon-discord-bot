import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import _support  # noqa: F401

try:
    import discord
    import simpleeval

    REAL = not isinstance(discord, MagicMock) and not isinstance(simpleeval, MagicMock)
except ImportError:
    REAL = False

if REAL:
    import bot as botmod


@unittest.skipUnless(REAL, "needs real discord.py and simpleeval")
class CalcCommandPower(unittest.IsolatedAsyncioTestCase):
    async def _calc(self, expr) -> str:
        ctx = SimpleNamespace(send=AsyncMock())
        await botmod.calc_exp.callback(ctx, expr=expr)
        return ctx.send.await_args.args[0]

    async def test_square_of_a_large_base(self):
        self.assertIn("1048576", await self._calc("1024**2"))

    async def test_huge_power_is_still_refused(self):
        self.assertIn("NumberTooHigh", await self._calc("10**100000"))


if __name__ == "__main__":
    unittest.main()
