"""The Textual interface. The same app runs in a terminal and in a browser."""
import threading
import time

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.theme import Theme
from textual.widgets import (Button, DataTable, Footer, Input, Label, ProgressBar, Select, SelectionList, Static,
                             TabbedContent, TabPane, TextArea)
from textual.widgets.selection_list import Selection

from . import analysis, cribs as X, huntview, kryptos, lang as L, samples, solvers, update

THEMES = [
    Theme("cipher-dark", dark=True, primary="#3987e5", secondary="#7d8794", accent="#3987e5", foreground="#e6e8eb",
          background="#14161a", surface="#1b1e23", panel="#262a31", success="#4caf6d", warning="#e0a43a", error="#e5645a"),
    Theme("cipher-light", dark=False, primary="#2a6fc9", secondary="#68717d", accent="#2a6fc9", foreground="#1c2026",
          background="#f6f7f8", surface="#ffffff", panel="#e6e9ed", success="#23803f", warning="#8f5c00", error="#b8372d"),
]
BLOCKS = " ▁▂▃▄▅▆▇█"
AZ = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
KEYWORD_TIP = ("The keyword that mixes the alphabet or the square: used by the Vigenère family and dictionary attacks, "
               "keyword vs known plaintext, Playfair, Bifid and Trifid. Four-square and Two-square take two keywords "
               "with a comma between them, for example BAKER STREET, MORIARTY. Nihilist and ADFGVX don't use it.")


class Columns(Static):
    """A small column chart. Hover a column for its exact value."""

    def __init__(self, step=2, rows=5, muted=False, **kw):
        super().__init__(**kw)
        self.step, self.rows, self.muted = step, rows, muted
        self.labels, self.values, self.tips, self.top = [], [], [], 1.0

    def show(self, labels, values, tips, top=None):
        self.labels, self.values, self.tips = labels, values, tips
        self.top = top or max(values, default=0) or 1
        colours = self.app.theme_variables
        bar = colours["secondary" if self.muted else "primary"]
        out = Text(no_wrap=True)
        for row in range(self.rows - 1, -1, -1):
            for v in values:
                fill = round(min(v / self.top, 1) * self.rows * 8) - row * 8
                out.append(BLOCKS[max(0, min(8, fill))].ljust(self.step), bar)
            out.append("\n")
        out.append("".join(str(x).ljust(self.step) for x in labels), "bold" if not self.muted else colours["secondary"])
        self.update(out)

    def on_mouse_move(self, event):
        i = event.x // self.step
        self.tooltip = self.tips[i] if 0 <= i < len(self.tips) else None


class CipherLab(App):
    TITLE = "Cipherlab"
    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (100, "-wide")]
    BINDINGS = [
        Binding("ctrl+g", "attack", "Run attacks", priority=True),
        Binding("ctrl+l", "next_layer", "Next layer", priority=True),
        Binding("ctrl+b", "back", "Back a layer", priority=True),
        Binding("escape", "halt", "Stop"),
    ]
    CSS = """
    #main { height: 1fr; }
    #left { width: 38; padding: 1 2; background: $surface; }
    .-wide #left { width: 2fr; max-width: 60; }
    #right { width: 3fr; }
    .-narrow #main { layout: vertical; }
    .-narrow #left { width: 100%; height: 13; padding: 0 1; overflow-y: auto; }
    .-narrow #right { width: 100%; height: 1fr; }
    .field { color: $text-muted; margin-top: 1; }
    .-narrow .field { margin-top: 0; }
    #title { text-style: bold; }
    #cipherhead { height: auto; margin-top: 1; }
    #cipherhead Label { margin-top: 0; width: 1fr; }
    .-narrow #cipherhead { margin-top: 0; }
    #clear { width: auto; min-width: 9; color: $primary; background: $panel; }
    #cipher { height: 1fr; min-height: 5; border: tall $panel; }
    #cipher:focus { border: tall $primary; }
    .-narrow #cipher { height: 5; }
    #note { color: $text-muted; height: auto; }
    #layer { height: auto; color: $primary; }
    TabPane { padding: 1 2; }
    .-narrow TabPane { padding: 0 1; }
    .head { text-style: bold; margin-top: 1; }
    .sub { color: $text-muted; }
    #typical { margin-top: 1; }
    Columns { height: auto; width: auto; }
    #facts, #repeats { height: auto; }
    #attacks { height: auto; max-height: 1fr; border: none; padding: 0; background: $background; }
    #why { height: auto; min-height: 4; margin: 1 0; padding: 0 1; border-left: outer $primary; }
    .row { height: auto; }
    .row Button { margin-right: 1; }
    #status { height: auto; }
    #progress { height: 1; margin-bottom: 1; }
    #table { height: auto; max-height: 14; background: $background; scrollbar-size-horizontal: 0; }
    .-narrow #table { max-height: 5; }
    #answer { height: 1fr; margin: 1 0; padding: 0 1; border-left: outer $primary; }
    #hunthead { margin-bottom: 1; }
    #huntlabel { width: auto; padding: 1 1 0 0; }
    #huntdir { width: 1fr; max-width: 50; }
    .-narrow #huntlabel { display: none; }
    .-narrow #hunthead { margin-bottom: 0; }
    """

    def __init__(self, sample="caesar"):
        super().__init__()
        self.report, self.found, self.stop = None, {}, threading.Event()
        self.history, self.first = [], samples.BY_ID.get(sample, samples.SAMPLES[0])
        self.run_id, self.total, self.finished, self.began, self.errors = 0, 0, 0, 0.0, []
        self.running, self.dirty, self.shown, self.pick = False, False, [], None

    def compose(self) -> ComposeResult:
        with Horizontal(id="main"):
            with Vertical(id="left"):
                yield Label("Cipherlab", id="title")
                yield Label("Sample", classes="field")
                yield Select([("Your own text", "own")] + [(s.title, s.id) for s in samples.SAMPLES], value=self.first.id, allow_blank=False, id="sample")
                yield Static("", id="note")
                with Horizontal(id="cipherhead"):
                    yield Label("Ciphertext (paste your own here)", classes="field")
                    yield Button("Clear", id="clear", compact=True, tooltip="Empty the box and the keyword, ready to paste")
                yield TextArea(self.first.text, id="cipher", soft_wrap=True)
                yield Static("", id="layer")
                yield Label("Language", classes="field")
                yield Select([("Try all five", "all")] + [(n, k) for k, n in L.NAMES.items()], value="all", allow_blank=False, id="lang")
                yield Label("Alphabet keyword, if you know one", classes="field")
                yield Input(placeholder="for example KRYPTOS", id="alphabet", tooltip=KEYWORD_TIP)
                yield Label("Known plaintext, as position:LETTERS", classes="field")
                yield Input(placeholder="for example 64:BERLIN 70:CLOCK", id="cribs")
            with Vertical(id="right"):
                with TabbedContent(id="tabs"):
                    with TabPane("1 Evidence", id="evidence"):
                        with VerticalScroll():
                            yield Static(id="facts")
                            with Vertical(id="charts", classes="row"):
                                yield Label("Letters in this text", id="freqhead", classes="head")
                                yield Columns(id="freq")
                                yield Label("", id="typical", classes="sub")
                                yield Columns(id="expected", muted=True)
                                yield Label("", id="keylength", classes="head")
                                yield Columns(step=3, id="periods")
                                yield Static(id="repeats")
                    with TabPane("2 Attacks", id="plan"):
                        yield Label("Ranked by the evidence. Space turns one on or off.", classes="sub")
                        yield SelectionList(id="attacks")
                        yield Static(id="why")
                        with Horizontal(classes="row"):
                            yield Button("Run attacks", id="go", variant="primary")
                            yield Button("Select all", id="all")
                    with TabPane("3 Results", id="results"):
                        yield Static("Nothing has run yet. Choose attacks in tab 2, or press Ctrl+G.", id="status")
                        yield ProgressBar(id="progress", show_eta=False)
                        yield DataTable(id="table", cursor_type="row", zebra_stripes=False)
                        with VerticalScroll(id="answer"):
                            yield Static(id="detail")
                        with Horizontal(classes="row"):
                            yield Button("Next layer", id="next", tooltip="Use this result as the new ciphertext")
                            yield Button("Copy text", id="copy")
                            yield Button("Stop", id="halt")
                    with TabPane("4 Kryptos", id="kryptos"):
                        with VerticalScroll():
                            yield Static(id="clues")
                    with TabPane("5 Hunt", id="hunt"):
                        with Horizontal(classes="row", id="hunthead"):
                            yield Label("Long search to follow", classes="sub", id="huntlabel")
                            yield Select([], prompt="No hunt output found", id="huntdir", allow_blank=True)
                            yield Button("Check for updates", id="update", tooltip="Ask GitHub whether there is a newer Cipherlab")
                        with VerticalScroll(id="huntscroll"):
                            yield Static(id="huntview")
        yield Footer()

    def on_mount(self):
        for t in THEMES:
            self.register_theme(t)
        self.theme = "cipher-dark"
        self.query_one(DataTable).add_columns("Verdict", "Trust", "Cribs", "Cipher", "Language", "Reads as")
        self.query_one("#clues").update(clue_sheet())
        self.query_one("#progress").display = False
        self.set_interval(0.2, self.refresh_results)
        self.set_interval(2, self.refresh_hunt)
        self.theme_changed_signal.subscribe(self, lambda _: self.draw())
        self.warm_up()

    def on_unmount(self):
        self.stop.set()

    @work(thread=True, group="warm")
    def warm_up(self):
        """Load compiled code and word lists before they are needed."""
        solvers.run(analysis.analyze("WARMINGUPTHESOLVERSNOW"), [("mono", "en"), ("vigenere", "en"), ("columnar", "en"), ("dictionary", "en")],
                    workers=1, stop=self.stop)

    # ---- input -> evidence -------------------------------------------------
    @on(Select.Changed, "#sample")
    def pick_sample(self, e):
        if e.value == "own":
            self.empty()
            return
        s = samples.BY_ID[e.value]
        self.history.clear()
        self.query_one("#note").update(s.note)
        self.query_one("#alphabet", Input).value = s.alphabet
        self.query_one("#cribs", Input).value = s.cribs
        self.query_one("#cipher", TextArea).load_text(s.text)
        self.query_one("#tabs", TabbedContent).active = "evidence"

    @on(Button.Pressed, "#clear")
    def clear(self):
        self.query_one("#sample", Select).value = "own"  # so any sample can be picked again afterwards
        self.empty()

    def empty(self):
        self.history.clear()
        self.query_one("#note").update("Paste or type a ciphertext below.")
        self.query_one("#alphabet", Input).value = ""
        self.query_one("#cribs", Input).value = ""
        box = self.query_one("#cipher", TextArea)
        box.load_text("")
        box.focus()
        self.query_one("#tabs", TabbedContent).active = "evidence"

    @on(TextArea.Changed, "#cipher")
    @on(Select.Changed, "#lang")
    @on(Input.Changed, "#cribs")
    def changed(self):
        if getattr(self, "_debounce", None):
            self._debounce.stop()
        self._debounce = self.set_timer(0.15, self.reanalyze)

    def reanalyze(self):
        """New input: old results no longer apply."""
        self.stop.set()
        self.run_id += 1
        self.running, self.found, self.shown, self.pick = False, {}, [], None
        lang = self.query_one("#lang", Select).value
        self.report = analysis.analyze(self.query_one("#cipher", TextArea).text, None if lang == "all" else lang,
                                       self.query_one("#cribs", Input).value)
        self.query_one("#progress").display = False
        self.query_one("#status").update("Nothing has run yet. Choose attacks in tab 2, or press Ctrl+G.")
        self.query_one(DataTable).clear()
        self.query_one("#detail").update("")
        n = len(self.history)
        self.query_one("#layer").update(f"Layer {n + 1}. Ctrl+B goes back." if n else "")
        self.draw()

    def draw(self):
        r = self.report
        if r is None:
            return
        facts = Text()
        for f in r.facts:
            facts.append("• " + f + "\n")
        if r.crib_facts:
            facts.append("\nKnown plaintext\n", "bold")
            for f in r.crib_facts:
                facts.append("• " + f + "\n")
            if r.cribs:
                facts.append("\n" + kryptos.alignment(r.text, r.cribs, width=48) + "\n")
        self.query_one("#facts").update(facts if r.raw else Text("Paste a ciphertext on the left, or pick a sample."))
        self.query_one("#charts").display = (len(r.arr) >= 8 and not r.layers) or r.tokens is not None
        self.query_one("#keylength").display = self.query_one("#periods").display = r.tokens is None
        chart = self.query_one("#freq", Columns)
        chart.step = 2
        if r.tokens is not None:
            lg, n = self.query_one("#lang", Select).value, len(r.tokens)
            lg = "en" if lg == "all" else lg
            self.query_one("#freqhead").update(f"Commonest symbols in this text ({len(r.names)} in all)")
            chart.step = 3 if max(map(len, r.names)) > 1 else 2
            fits = 24 if chart.step == 3 else 34
            usual = sorted(zip(AZ, L.UNI[lg]), key=lambda t: -t[1])
            top = max(r.freq.max(), usual[0][1])
            chart.show(r.names[:fits], list(r.freq[:fits]), [f"{c}: {round(f * n)} of {n} ({f:.1%})" for c, f in zip(r.names, r.freq)], top)
            self.query_one("#typical").update(f"Typical {L.NAMES[lg]}, most to least common, at the same scale")
            self.query_one("#expected", Columns).show([c for c, _ in usual], [f for _, f in usual],
                                                      [f"{c}: {f:.1%} in {L.NAMES[lg]}" for c, f in usual], top)
            rep = Text("\nRepeated chunks: ", "bold")
            rep.append("   ".join(f"{k} ×{len(v)}" for k, v in r.repeats[:8]) or "none of three symbols or more", "not bold")
            self.query_one("#repeats").update(rep)
        elif self.query_one("#charts").display:
            self.query_one("#freqhead").update("Letters in this text")
            lg = r.natural[0] if r.natural[1] > r.shifted[2] else r.shifted[0]
            n, back = len(r.arr), {v: k for k, v in r.symbols.items()}
            order = list(range(26))
            if back:  # symbols have no alphabetical order, so compare from commonest to rarest
                lg = r.natural[0] if self.query_one("#lang", Select).value != "all" else "en"
                order.sort(key=lambda i: -L.UNI[lg][i])
            usual = [(AZ[i], L.UNI[lg][i]) for i in order]
            top = max(r.freq.max(), L.UNI[lg].max())
            name = [back.get(c, "" if back else c) for c in AZ]
            self.query_one("#freq", Columns).show(
                name, list(r.freq), [f"{c or 'unused'}: {round(f * n)} of {n} ({f:.1%})" for c, f in zip(name, r.freq)], top)
            self.query_one("#typical").update(f"Typical {L.NAMES[lg]}, " + ("most to least common" if back else "for comparison"))
            self.query_one("#expected", Columns).show(
                [c for c, _ in usual], [f for _, f in usual], [f"{c}: {f:.1%} in {L.NAMES[lg]}" for c, f in usual], top)
            self.query_one("#keylength").update(
                f"Repeating key? Length {r.period} stands out" if r.period else
                "Repeating key? Unlikely: column 1 is already as tall as real language" if r.ic >= 0.058 else
                "Repeating key? No length stands out")
            self.query_one("#periods", Columns).show(
                [p for p, _ in r.periodic], [v for _, v in r.periodic],
                [f"Key length {p}: index of coincidence {v:.4f}" for p, v in r.periodic], max(0.08, *(v for _, v in r.periodic)))
            rep = Text("\nRepeated chunks: ", "bold")
            shown = "   ".join(f"{''.join(back.get(c, c) for c in k)} ×{len(v)}" for k, v in r.repeats[:8])
            rep.append(shown or "none of three letters or more", "not bold")
            self.query_one("#repeats").update(rep)
        attacks = self.query_one("#attacks", SelectionList)
        attacks.clear_options()
        lead = r.suggestions[0].weight if r.suggestions else 0
        for s in r.suggestions:
            line = Text(f"{s.title:<34}")
            line.append(s.strength, {"strong": self.theme_variables["success"], "possible": self.theme_variables["warning"]}
                        .get(s.strength, self.theme_variables["secondary"]))
            attacks.add_option(Selection(line, s.solver, s.weight >= 0.3 or s.weight == lead))
        if r.suggestions:
            attacks.highlighted = 0
            self.explain(0)
        else:
            self.query_one("#why").update("Nothing to try yet.")
        self.query_one("#go").disabled = not r.suggestions

    @on(SelectionList.SelectionHighlighted, "#attacks")
    def highlight(self, e):
        self.explain(e.selection_index)

    def explain(self, i):
        if self.report and 0 <= i < len(self.report.suggestions):
            s = self.report.suggestions[i]
            self.query_one("#why").update(Text.assemble((s.title + "\n", "bold"), s.why))

    # ---- attacks -> results ------------------------------------------------
    @on(Button.Pressed, "#all")
    def select_all(self):
        self.query_one("#attacks", SelectionList).select_all()

    @on(Button.Pressed, "#go")
    def go(self):
        self.action_attack()

    def action_attack(self):
        chosen = self.query_one("#attacks", SelectionList).selected
        if not chosen:
            self.notify("Turn on at least one attack first.", severity="warning")
            self.query_one("#tabs", TabbedContent).active = "plan"
            return
        self.stop.set()
        self.stop = threading.Event()
        self.run_id += 1
        lang = self.query_one("#lang", Select).value
        jobs = solvers.jobs_for(chosen, None if lang == "all" else lang)
        self.found, self.shown, self.pick, self.errors = {}, [], None, []
        self.total, self.finished, self.began, self.running, self.dirty = len(jobs), 0, time.perf_counter(), True, True
        self.query_one("#progress", ProgressBar).update(total=len(jobs), progress=0)
        self.query_one("#progress").display = True
        self.query_one("#tabs", TabbedContent).active = "results"
        self.query_one(DataTable).focus()
        hints = {"alphabet": self.query_one("#alphabet", Input).value, "cribs": self.query_one("#cribs", Input).value}
        self.crack(self.report, jobs, hints, self.stop, self.run_id)

    @work(thread=True, group="crack")
    def crack(self, report, jobs, hints, stop, run_id):
        def candidate(job, c):
            if run_id == self.run_id:
                old = self.found.get(job)
                if old is None or solvers.better(c, old):
                    self.found[job] = c
                    self.dirty = True

        def done(job, seconds, error):
            if run_id == self.run_id:
                self.finished += 1
                self.dirty = True
                if error:
                    self.errors.append(f"{solvers.TITLES[job[0]]}: {error}")

        solvers.run(report, jobs, hints, candidate, done, stop)
        if run_id == self.run_id:
            self.running, self.dirty = False, True

    def refresh_results(self):
        if not self.dirty:
            return
        self.dirty = False
        took, halted = time.perf_counter() - self.began, self.stop.is_set()
        # Different attacks often reach the same plaintext. Keep the simplest route, except
        # that working a key out teaches more than finding it in a dictionary.
        rows, seen = [], {}
        for job, c in sorted(list(self.found.items()), key=lambda t: solvers.rank(t[1])):
            same = L.fold(c.text).replace(" ", "")
            if same not in seen:
                seen[same] = len(rows)
                rows.append((job, c))
            elif rows[seen[same]][1].solver == "dictionary" and c.verdict == "Solved":
                rows[seen[same]] = (job, c)
        self.shown = rows[:12]
        self.query_one("#progress", ProgressBar).update(progress=self.finished)
        top = self.shown[0][1] if self.shown else None
        if self.running:
            msg = f"Running {self.total} attacks in parallel, {self.finished} finished."
        else:
            self.query_one("#progress").display = False
            verb = "Stopped" if halted else "Finished"
            msg = f"{verb} after {took:.1f} s. "
            if top is None:
                msg += "Nothing came out of these attacks. Try selecting more of them in tab 2."
            elif top.verdict == "Solved":
                msg += f"Solved: {top.cipher}" + (f", {L.NAMES[top.lang]}." if top.lang else ".")
            elif top.solver == "encodings":
                msg += "One layer removed. Choose Next layer to continue."
            else:
                msg += "Not solved. The rows below are the best guesses, not answers. Try more attacks, or a longer text."
        if self.errors:
            msg += f" {len(self.errors)} attack(s) failed: {self.errors[0]}"
        self.query_one("#status").update(Text(msg))
        table, v = self.query_one(DataTable), self.theme_variables
        keep = self.pick
        table.clear()
        ink = {"Solved": v["success"], "Promising": v["warning"], "Unlikely": v["secondary"]}
        for job, c in self.shown:
            layer = c.solver == "encodings" and c.verdict != "Solved"
            verdict = Text("Decoded", v["primary"]) if layer else Text(c.verdict, ink[c.verdict])
            cribs = f"{c.cribs[0]}/{c.cribs[1]}" if c.cribs else "-"
            table.add_row(verdict, "-" if layer else f"{c.confidence:.0%}", cribs, c.cipher, L.NAMES.get(c.lang, "-"),
                          Text(" ".join(c.pretty[:60].split())), key="/".join(job))
        keys = ["/".join(j) for j, _ in self.shown]
        if keys:
            i = keys.index(keep) if keep in keys else 0
            table.move_cursor(row=i)
            self.detail(i)

    @on(DataTable.RowHighlighted, "#table")
    def row(self, e):
        if e.row_key and e.row_key.value and 0 <= e.cursor_row < len(self.shown) and table_has_focus(self):
            self.pick = e.row_key.value if e.cursor_row else None  # row 0 means "follow the leader"
            self.detail(e.cursor_row)

    def detail(self, i):
        c = self.shown[i][1]
        t = Text()
        t.append(c.pretty.strip()[:4000] + "\n\n")
        t.append("Key  ", "bold"); t.append(c.key + "\n")
        t.append("How  ", "bold"); t.append(c.how + "\n")
        if c.cribs:
            t.append("Cribs  ", "bold"); t.append(f"{c.cribs[0]} of {c.cribs[1]} known letters right\n")
        if c.caution:
            t.append("Careful  ", "bold " + self.theme_variables["warning"]); t.append(c.caution + "\n")
        self.query_one("#detail").update(t)

    def current(self):
        i = self.query_one(DataTable).cursor_row
        return self.shown[i][1] if 0 <= i < len(self.shown) else None

    @on(Button.Pressed, "#next")
    def next_button(self):
        self.action_next_layer()

    def action_next_layer(self):
        c = self.current()
        if not c:
            self.notify("Run an attack first, then pick a result to continue from.", severity="warning")
            return
        self.history.append(self.query_one("#cipher", TextArea).text)
        self.query_one("#cipher", TextArea).load_text(c.text)
        self.query_one("#tabs", TabbedContent).active = "evidence"

    def action_back(self):
        if self.history:
            self.query_one("#cipher", TextArea).load_text(self.history.pop())
            self.query_one("#tabs", TabbedContent).active = "evidence"
        else:
            self.notify("This is the first layer.")

    @on(Button.Pressed, "#copy")
    def copy(self):
        if c := self.current():
            self.copy_to_clipboard(c.pretty)
            self.notify("Copied.")

    @on(Button.Pressed, "#halt")
    def halt_button(self):
        self.action_halt()

    def action_halt(self):
        if self.running:
            self.stop.set()

    _update = None  # an update found by the button and not installed yet

    @on(Button.Pressed, "#update")
    def update_pressed(self, e):
        e.button.disabled = True
        self.update_work(self._update)

    @work(thread=True, group="update")
    def update_work(self, found):
        """First press: ask GitHub. Second press, if there was something: install it."""
        try:
            if found is None:
                status = update.check()
                self.call_from_thread(self.update_checked, status)
            else:
                update.apply(found)
                self.call_from_thread(self.update_installed)
        except update.UpdateError as e:
            self.call_from_thread(self.update_failed, str(e))

    def update_checked(self, status):
        button = self.query_one("#update", Button)
        button.disabled = False
        if status.available:
            self._update, button.label, button.variant = status, "Update now", "primary"
        self.notify(update.describe(status), title="Updates", markup=False, timeout=12)

    def update_installed(self):
        self._update, self.query_one("#update", Button).label = None, "Restart to finish"
        self.notify("Updated. Close Cipherlab and start it again to use it.", title="Updates", timeout=12)

    def update_failed(self, why):
        button = self.query_one("#update", Button)
        self._update, button.label, button.variant, button.disabled = None, "Check for updates", "default", False
        self.notify(why, title="Can't update", severity="error", markup=False, timeout=15)

    HUNT_ROOT = "."

    @on(TabbedContent.TabActivated, "#tabs")
    def tab_changed(self, e):
        if e.pane.id == "hunt":
            self.refresh_hunt()

    @on(Select.Changed, "#huntdir")
    def hunt_picked(self, e):
        self.refresh_hunt()

    def refresh_hunt(self):
        """Redraw the Hunt tab from the chosen folder's status, while the tab is showing."""
        if self.query_one("#tabs", TabbedContent).active != "hunt":
            return
        pick = self.query_one("#huntdir", Select)
        try:
            runs = [str(d) for d in huntview.find_runs(self.HUNT_ROOT)]
        except OSError:
            runs = []
        if [str(o) for o in getattr(self, "_hunt_runs", [])] != runs:
            self._hunt_runs = runs
            chosen = pick.value if pick.value in runs else (runs[0] if runs else Select.BLANK)
            with pick.prevent(Select.Changed):
                pick.set_options([(r, r) for r in runs])
                pick.value = chosen
        view = self.query_one("#huntview", Static)
        if pick.value is Select.BLANK or not runs:
            view.update(huntview.none_found(self.HUNT_ROOT))
            return
        v = self.theme_variables
        ink = {"success": v["success"], "warning": v["warning"], "primary": v["primary"], "muted": "dim"}
        view.update(huntview.render(huntview.read(pick.value), pick.value, ink=ink))


def clue_sheet():
    """The Kryptos tab: K4 with its clues in place, what they prove, and where they came from."""
    t = Text()
    t.append("Kryptos K4\n", "bold")
    t.append("97 letters, unsolved by cryptanalysis. Pick the K4 sample to work on it with these clues filled in.\n\n", "dim")
    t.append(kryptos.alignment(width=49) + "\n\n")
    t.append("What the clues prove on their own\n", "bold")
    for f in X.analyse(L.letters(kryptos.K4), kryptos.CRIBS):
        t.append("• " + f + "\n")
    t.append("\nKey letters the clues would need, in order (a repeating key would repeat here)\n", "bold")
    c = L.letters(kryptos.K4)
    for a in ("", "KRYPTOS"):
        for fam, (name, rule) in X.FAMILIES.items():
            label = f"{name}, {'KRYPTOS' if a else 'ordinary'} alphabet ({rule})"
            t.append(f"{label:<48}", "dim"); t.append(X.key_text(X.implied_key(c, kryptos.CRIBS, fam, a), a) + "\n")
    t.append("\nPublished clues\n", "bold")
    tag = {"crib": "Clue  ", "hint": "Hint  ", "context": "Context  "}
    for cl in kryptos.CLUES:
        t.append(tag[cl.kind], "bold" if cl.kind != "context" else "dim")
        t.append(f"{cl.when}. {cl.text}\n")
        t.append(f"    {cl.source}\n", "dim")
    t.append("\nThe solved sections\n", "bold")
    for name, (how, text) in kryptos.SOLVED.items():
        t.append(f"{name}  ", "bold"); t.append(how + "\n", "dim"); t.append(text + "\n\n")
    return t


def table_has_focus(app):
    return isinstance(app.focused, DataTable)
