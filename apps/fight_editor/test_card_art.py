"""Every card the simulator knows has a portrait in the local game install."""
import unittest

from sts_lightspeed.enums import CARDS

from .card_art import CardArt
from .server import GAME_JAR


@unittest.skipUnless(GAME_JAR.is_file(), 'no local Slay the Spire install')
class Coverage(unittest.TestCase):
    def test_every_card_has_a_png_portrait(self):
        art = CardArt(GAME_JAR)
        self.assertEqual(set(art.labels()), set(CARDS[1:]))
        self.assertTrue(all(art.png(card).startswith(b'\x89PNG') for card in CARDS[1:]))


if __name__ == '__main__':
    unittest.main()
