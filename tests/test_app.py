import asyncio

import pytest
from textual.widgets import DataTable, Select, TextArea, TabbedContent

from cipherlab.app import CipherLab


async def wait(pilot, cond, seconds=20):
    for _ in range(seconds * 10):
        await pilot.pause(0.1)
        if cond():
            return
    raise AssertionError("timed out")


async def attack(app, pilot):
    await pilot.press("ctrl+g")
    await wait(pilot, lambda: app.shown and not app.running and not app.dirty)


async def test_crack_caesar():
    app = CipherLab()
    async with app.run_test(size=(130, 45)) as pilot:
        await wait(pilot, lambda: app.report)
        await attack(app, pilot)
        assert app.query_one(TabbedContent).active == "results"
        assert app.shown[0][1].cipher == "Caesar shift"
        assert app.query_one(DataTable).row_count >= 1


async def test_onion_layers_and_back():
    app = CipherLab("layers")
    async with app.run_test(size=(130, 45)) as pilot:
        await wait(pilot, lambda: app.report)
        await attack(app, pilot)
        await pilot.press("ctrl+l")
        await wait(pilot, lambda: app.report.raw.startswith("PNYY"))
        await attack(app, pilot)
        assert app.shown[0][1].text.startswith("CALL ME ISHMAEL")
        await pilot.press("ctrl+b")
        await wait(pilot, lambda: app.report.layers)


async def test_changing_input_discards_running_attack():
    app = CipherLab("mono")
    async with app.run_test(size=(130, 45)) as pilot:
        await wait(pilot, lambda: app.report)
        await pilot.press("ctrl+g")
        app.query_one("#sample", Select).value = "k4"
        await wait(pilot, lambda: app.report.raw.startswith("OBKR"))
        await pilot.pause(2)
        assert not app.shown and app.query_one(DataTable).row_count == 0


@pytest.mark.parametrize("text", ["", "HI", "[bold]not markup[/", "日本語", "😀" * 30])
async def test_odd_input(text):
    app = CipherLab()
    async with app.run_test(size=(80, 24)) as pilot:
        await wait(pilot, lambda: app.report)
        app.query_one(TextArea).load_text(text)
        await wait(pilot, lambda: app.report.raw == text.strip())
        await pilot.press("ctrl+g")
        await pilot.pause(1)


@pytest.mark.slow
async def test_zodiac_in_the_interface():
    app = CipherLab("z408")
    async with app.run_test(size=(130, 45)) as pilot:
        await wait(pilot, lambda: app.report)
        await attack(app, pilot)
        assert app.shown[0][1].text.startswith("ILIKEKILLING")
        app.query_one("#sample", Select).value = "caesar"
        await wait(pilot, lambda: app.report.tokens is None)
        assert app.query_one("#periods").display


@pytest.mark.slow
async def test_z340_cracks_in_the_interface():
    app = CipherLab("z340")
    async with app.run_test(size=(130, 45)) as pilot:
        await wait(pilot, lambda: app.report)
        assert app.report.suggestions[0].solver == "z340"
        await pilot.press("ctrl+g")  # the width search plus the attack take longer than the others
        await wait(pilot, lambda: app.shown and not app.running and not app.dirty, seconds=180)
        assert app.shown[0][1].text.startswith("TOSHERLOCKHOLMES")
        assert app.shown[0][1].verdict == "Solved"


async def test_clear_empties_box_and_sample_can_be_picked_again():
    app = CipherLab("k1")
    async with app.run_test(size=(130, 45)) as pilot:
        await wait(pilot, lambda: app.report)
        assert app.query_one("#alphabet").value == "KRYPTOS"
        for _ in range(2):  # the second time, the sample menu already says "Your own text"
            await pilot.click("#clear")
            await wait(pilot, lambda: app.report.raw == "")
            box = app.query_one("#cipher", TextArea)
            assert box.text == "" and app.query_one("#alphabet").value == "" and app.focused is box
            await pilot.press("H", "E", "Y")
            await wait(pilot, lambda: app.report.raw == "HEY")
        app.query_one("#sample", Select).value = "k1"
        await wait(pilot, lambda: app.report.raw.startswith("EMUF"))
        assert app.query_one("#alphabet").value == "KRYPTOS"


@pytest.mark.slow
async def test_k4_fills_in_clues_and_kryptos_tab():
    from textual.widgets import Input
    app = CipherLab("k4")
    async with app.run_test(size=(130, 45)) as pilot:
        await wait(pilot, lambda: app.report and app.report.cribs)
        assert app.query_one("#cribs", Input).value == "22:EASTNORTHEAST 64:BERLINCLOCK"
        assert app.report.suggestions[0].solver == "cribkey"
        assert "BERLINCLOCK" in str(app.query_one("#clues").render())
        await attack(app, pilot)
        assert all(c.cribs and c.cribs[1] == 24 for _, c in app.shown)
        assert all(c.verdict != "Solved" for _, c in app.shown)


async def test_hunt_tab_follows_a_run_folder(tmp_path):
    from tests.test_huntview import SUMMARY

    (tmp_path / "hunt-a").mkdir()
    (tmp_path / "hunt-a" / "summary.txt").write_text(SUMMARY, encoding="cp1252")  # as older versions did on Windows
    app = CipherLab("k4")
    app.HUNT_ROOT = str(tmp_path)
    async with app.run_test(size=(130, 45)) as pilot:
        await wait(pilot, lambda: app.report)  # let the first analysis finish before the app closes
        app.query_one(TabbedContent).active = "hunt"
        await wait(pilot, lambda: "THISISTHEANSWER" in str(app.query_one("#huntview").render()))
        assert app.query_one("#huntdir").value == str(tmp_path / "hunt-a")


@pytest.mark.parametrize("sample,start", [("nihilist", "ITWASTHEBESTOFTIMES"), ("adfgvx", "CALLMEISHMAEL"), pytest.param("bifid", "ALICEWAS", marks=pytest.mark.slow)])
async def test_square_ciphers_in_the_interface(sample, start):
    app = CipherLab(sample)
    async with app.run_test(size=(130, 45)) as pilot:
        await wait(pilot, lambda: app.report)
        await pilot.press("ctrl+g")  # these attacks take longer than the others
        await wait(pilot, lambda: app.shown and not app.running and not app.dirty, seconds=180)
        assert app.shown[0][1].text.startswith(start)
