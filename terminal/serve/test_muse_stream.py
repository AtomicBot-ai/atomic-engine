"""Muse's message boundary can cross any pair of socket writes."""
import unittest

from serve.frontend import MuseOutputParser


class MuseStream(unittest.TestCase):
    def parse(self, chunks):
        parser = MuseOutputParser(call_format="muse")
        events = [e for chunk in chunks for e in parser.feed(chunk)] + parser.finish()
        self.assertTrue(all(e.kind == "content" for e in events))
        return "".join(e.text for e in events)

    def test_boundaries(self):
        for prefix in ("", " to=self<|message|>private<|eom|><|start|>assistant",
                       " to=commentary<|message|>status<|eom|><|start|>assistant"):
            raw = prefix + " to=user<|message|>Привет <3<|eot|>ignored"
            for cut in range(len(raw) + 1):
                self.assertEqual(self.parse([raw[:cut], raw[cut:]]), "Привет <3")
            self.assertEqual(self.parse(raw), "Привет <3")

    def test_hidden_and_incomplete(self):
        for raw in ("plain", " to=self<|message|>private", " to=user<|mess",
                    " to=tool<|message|>payload", " to=self<|message|> to=user<|message|>x"):
            self.assertEqual(self.parse(raw), "")
        self.assertEqual(self.parse(" to=user<|message|>yes<|eo"), "yes")
