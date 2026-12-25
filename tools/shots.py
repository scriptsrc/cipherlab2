"""Save SVG screenshots of the interface for checking layout."""
import asyncio, sys
from pathlib import Path
from cipherlab.app import CipherLab

out = Path(sys.argv[1])


async def shot(sample, tab, size, theme="cipher-dark"):
    app = CipherLab(sample)
    async with app.run_test(size=size) as pilot:
        await pilot.pause(0.6)
        app.theme = theme
        if tab == "results":
            await pilot.press("ctrl+g")
            for _ in range(150):
                await pilot.pause(0.1)
                if app.shown and not app.running and not app.dirty:
                    break
        app.query_one("#tabs").active = tab
        await pilot.pause(0.5)
        app.save_screenshot(str(out / f"{sample}-{tab}-{size[0]}-{theme}.svg"))


async def main():
    await shot("vigenere", "evidence", (140, 44))
    await shot("goldbug", "evidence", (140, 44), "cipher-light")
    await shot("vigenere", "plan", (140, 44))
    await shot("k1", "results", (140, 44))
    await shot("caesar", "evidence", (80, 30))
    await shot("k4", "results", (80, 30))


asyncio.run(main())
