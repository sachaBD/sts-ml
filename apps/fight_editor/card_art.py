"""Card portraits read from a local Slay the Spire install's desktop-1.0.jar, keyed by the simulator's card names."""
import re
import zipfile

from sts_lightspeed.enums import CARDS

PORTRAITS = 'images/1024Portraits/'
COLORS = {'RED': 'red', 'GREEN': 'green', 'BLUE': 'blue', 'PURPLE': 'purple'}
# Cards whose portrait file is not named after the card, or is shared by two of a color's card kinds.
PORTRAIT_OF = {'BULLSEYE': 'blue/attack/lock_on', 'CRIPPLING_CLOUD': 'green/skill/crippling_poison',
               'LESSON_LEARNED': 'purple/attack/lessons_learned', 'WREATH_OF_FLAME': 'purple/skill/wreathe_of_flame',
               'SEEING_RED': 'red/skill/seeing_red', 'CLOTHESLINE': 'red/attack/clothesline'}


def slug(name):
    return re.sub(r'[^a-z0-9]', '', name.lower())


class CardArt:
    def __init__(self, jar_path):
        self.jar = zipfile.ZipFile(jar_path)
        by_slug = {}
        for member in self.jar.namelist():
            if member.startswith(PORTRAITS) and member.endswith('.png'):
                color, *_, stem = member.removeprefix(PORTRAITS).removesuffix('.png').split('/')
                by_slug.setdefault(slug(stem), []).append(member)
        self.members = {}
        for card in CARDS[1:]:
            if card in PORTRAIT_OF:
                self.members[card] = f'{PORTRAITS}{PORTRAIT_OF[card]}.png'
                continue
            base, _, suffix = card.rpartition('_')
            color = COLORS.get(suffix)
            found = by_slug.get(slug(base if color else card), [])
            found = [m for m in found if m.split('/')[2] == color] if color else found
            if len(found) == 1:
                self.members[card] = found[0]

    def labels(self):
        """Each card with a portrait, with its color (red, green, blue, purple, colorless, curse or status) and its
        kind (attack, skill, power, curse or status)."""
        return {card: dict(color=member.split('/')[2], kind=member.split('/')[-2]) for card, member in self.members.items()}

    def png(self, card):
        return self.jar.read(self.members[card])
