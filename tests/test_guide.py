"""Check the printable offline guide against the actual CLI and D3 template."""

from collections import Counter
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shlex
import unittest

from tools import inspect_d3, weekend


class Book(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.targets = []
        self.externals = []
        self.images = []
        self.executable_sources = []
        self.pages = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "section" and "page" in a.get("class", "").split():
            self.pages.append(a["id"])
        if tag == "a" and "href" in a:
            if a["href"].startswith("#"):
                self.targets.append(a["href"][1:])
            else:
                self.externals.append(a["href"])
        if tag in ("script", "link", "iframe", "object", "embed", "form"):
            self.executable_sources.extend(
                a[x] for x in ("action", "src", "href", "data") if x in a
            )
        if tag == "img":
            self.images.append(a["src"])


class Guide(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (weekend.ROOT / "docs" / "after-assembly.html").read_text(
            encoding="utf-8"
        )
        cls.d3 = (weekend.ROOT / "docs" / "d3-lab.html").read_text(encoding="utf-8")
        cls.commands = [
            (html.unescape(command), '<button class="copy"' in tail)
            for command, tail in re.findall(
                r"<kbd>([^<]*)</kbd>(.*?)</div>", cls.source
            )
        ]

    def test_every_page_and_all_destinations(self):
        b = Book()
        b.feed(self.source)
        self.assertEqual(b.pages, [f"p{x:02}" for x in range(1, 53)])
        self.assertFalse(set(b.targets) - set(b.ids))
        self.assertEqual(len(b.ids), len(set(b.ids)))
        for i in range(1, 53):
            self.assertIn(f"v{i:02}", b.ids)
        self.assertIn("第 300 帧", self.source)
        self.assertIn("F00L", self.source)
        self.assertIn("U09R", self.source)
        self.assertIn("U10R", self.source)

    def test_no_remote_resources_or_requests(self):
        for s in (self.source, self.d3):
            b = Book()
            b.feed(s)
            self.assertFalse(b.executable_sources)
            self.assertFalse(b.images)
            self.assertTrue(all(t.startswith("https://") for t in b.externals))
            self.assertNotRegex(
                s,
                r"\b(?:fetch|WebSocket|XMLHttpRequest|sendBeacon|EventSource|eval)\s*\(",
            )
            self.assertNotIn("data:image/", s)

    def test_commands_and_examples(self):
        used = set()
        guards = set()
        for command, copyable in self.commands:
            fields = shlex.split(command)
            if fields[:2] == ["python3", "-B"]:
                self.assertTrue((weekend.ROOT / Path(fields[2])).is_file(), command)
                if fields[2] == "tools/weekend.py":
                    used.add(fields[3])
                    self.assertIn(fields[3], weekend.TASKS)
            for opt in ("--single", "--allow-capture", "--axes="):
                if opt in command:
                    self.assertFalse(copyable, command)
                    guards.add(opt)
            self.assertNotIn("sudo ", command)
        self.assertEqual(guards, {"--single", "--allow-capture", "--axes="})
        self.assertEqual(used, set(weekend.TASKS) - {"verify"})
        self.assertIn(
            ("python3 -B tools/verify.py --full --timed-s6", True), self.commands
        )

    def test_sessions_match_handbook(self):
        s = (weekend.ROOT / "docs" / "sessions.html").read_text(encoding="utf8")
        parsed = Book()
        parsed.feed(s)
        self.assertFalse(parsed.executable_sources)
        self.assertFalse(parsed.images)
        self.assertIn("after-assembly.html#p01", parsed.externals)
        self.assertIn("d3-lab.html", parsed.externals)
        self.assertNotRegex(
            s, r"\b(?:fetch|WebSocket|XMLHttpRequest|sendBeacon|EventSource|eval)\s*\("
        )
        found = re.search(
            r'<script type="application/json" id="data">(.*?)</script>', s, re.S
        )
        self.assertIsNotNone(found)
        cards = json.loads(found.group(1))
        self.assertEqual(len(cards), 40)
        self.assertEqual(len({c["title"] for c in cards}), 40)
        for card in cards:
            self.assertIn(card["category"], {"离线", "隔离", "台架", "主板"})
            self.assertEqual(len(card["steps"]), len(card["until"]))
            self.assertEqual(sorted(set(card["until"])), card["until"])
            self.assertGreater(card["until"][0], 0)
            self.assertEqual(card["until"][-1], 180)
            self.assertTrue(card["proof"] and card["alt"] and card["req"])
            self.assertTrue(card["pages"])
            for page in card["pages"]:
                self.assertIn(f'id="p{page:02}"', self.source)
        self.assertIn("仅做替代练习", s)
        self.assertIn("任何进度都不能授权上电或运动", s)

    def test_d3_matches_paper_and_cli(self):
        group = re.search(r"const nodes=(\[.*\]);", self.d3)
        self.assertIsNotNone(group)
        nodes = json.loads(group.group(1))
        self.assertEqual([(x[0], x[2]) for x in nodes], list(inspect_d3.NODES.items()))
        counts = Counter(
            inspect_d3.NODES[a] == inspect_d3.NODES[b] for a, b in inspect_d3.PAIRS
        )
        self.assertEqual(counts, {True: 5, False: 23})
        self.assertIn("5 对", self.d3)
        self.assertIn("23 对", self.d3)
