"""Write src/Objects/Ships/captain_names.json: UQM's captains' names for each
race ("uqm"), then names of ours in the race's style ("StarAI"), 98 in all
(two full fleets). The user's names ("user") are kept from the file it
replaces.

Usage: python generate_captain_names.py [uqm base ships dir] [output json]

Both default to this repository's uqm_src/sc2/content/base/ships and
src/Objects/Ships/captain_names.json. The draws are seeded, so the output is
the same every run; review any new names before committing them.
"""
import json
import os
import random
import re
import sys

TOTAL = 98
ROOT = os.path.dirname(os.path.abspath(__file__))
uqm_ships = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "uqm_src", "sc2", "content", "base", "ships")
out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "src", "Objects", "Ships", "captain_names.json")

SOURCES = {
    "Androsynth": ("androsynth", "guardian"), "Arilou": ("arilou", "skiff"),
    "Chenjesu": ("chenjesu", "broodhome"), "Chmmr": ("chmmr", "avatar"),
    "Druuge": ("druuge", "mauler"), "Earthling": ("human", "cruiser"),
    "Ilwrath": ("ilwrath", "avenger"), "KohrAh": ("kohrah", "marauder"),
    "KzerZa": ("urquan", "dreadnought"), "Melnorme": ("melnorme", "trader"),
    "Mmrnmrhm": ("mmrnmhrm", "xform"), "Mycon": ("mycon", "podship"),
    "Orz": ("orz", "nemesis"), "Pkunk": ("pkunk", "fury"),
    "Shofixti": ("shofixti", "scout"), "Slylandro": ("slylandro", "probe"),
    "Spathi": ("spathi", "eluder"), "Supox": ("supox", "blade"),
    "Syreen": ("syreen", "penetrator"), "Thraddash": ("thraddash", "torch"),
    "Umgah": ("umgah", "drone"), "Utwig": ("utwig", "jugger"),
    "Vux": ("vux", "intruder"), "Yehat": ("yehat", "terminator"),
    "ZoqFotPik": ("zoqfotpik", "stinger"),
}

uqm = {}
for ship, (folder, prefix) in SOURCES.items():
    with open(os.path.join(uqm_ships, folder, f"{prefix}.txt"), encoding="utf-8") as fh:
        strings = [l.rstrip("\n") for l in fh if l.strip() and not l.startswith("#")]
    # NAME_OFFSET 5 (build.h); the rest are the story's: Tanaka and Katana, Fwiffo.
    uqm[ship] = strings[5:]
    assert len(uqm[ship]) == {"Shofixti": 18, "Spathi": 17}.get(ship, 16), ship

# Generated names must not contain any of these, case ignored.
BLOCKED = (
    "fuc", "fuk", "fuq", "shit", "cunt", "cock", "cok", "dick", "dik", "piss",
    "puss", "twat", "tit", "slut", "whor", "hore", "fag", "nig", "nazi", "rape",
    "porn", "sex", "anal", "anus", "bitch", "bastard", "damn", "crap", "wank",
    "jizz", "jiz", "cum", "spic", "kike", "chink", "gook", "wop", "wog", "coon",
    "homo", "dyke", "tranny", "retard", "butt", "boob", "prick", "turd", "arse",
    "negro", "paki", "jap", "gyp", "honk", "kkk", "hitler", "poo", "pee", "fart",
    "gay", "kill", "dead", "die", "nob", "knob", "bum", "hell", "suck", "sux",
    "lick", "slag", "skank", "pimp", "puta", "mierda", "scheiss", "merde", "kuso",
    "baka", "manko", "chinko", "unko", "shag", "bonk", "twit", "drunk", "dum",
    "pube", "smeg", "sod", "bugger", "wtf", "omg", "isis", "kunt", "kok", "fick",
    "spaz", "lame", "gimp", "tard", "cripple", "midget", "nonce", "pedo", "perv",
    "nude", "naked", "bra", "vag", "dild", "orgy", "cuck", "thot", "hoe",
    "dtf", "std", "fml", "milf", "bbw", "spliff", "yif", "naz", "vom", "ooo", "fok",
)


def clean(name):
    low = name.lower()
    return not any(word in low for word in BLOCKED)


def take(ship, candidates, rng=None, check=True):
    """UQM's names, then candidates not already used, until there are TOTAL."""
    names = list(uqm[ship])
    seen = {n.lower() for n in names}
    pool = list(candidates)
    if rng is not None:
        rng.shuffle(pool)
    for name in pool:
        if len(names) == TOTAL:
            break
        if name.lower() in seen or (check and not clean(name)):
            continue
        names.append(name)
        seen.add(name.lower())
    assert len(names) == TOTAL, (ship, len(names))
    return names


def generated(rng, make, count=4000):
    return [make(rng) for _ in range(count)]


def pick(rng, items):
    return rng.choice(items)


extra = {}
rng = random.Random(2418)

# Androsynth: designations like XR4-TI, JOR-15, 976-KILL.
L = "ABCDEFGHJKLMNPRSTVWXYZ"
def androsynth(r):
    form = r.randrange(4)
    letters = lambda n: "".join(r.choice(L) for _ in range(n))
    if form == 0:
        return f"{letters(r.choice((2, 3, 4)))}-{r.randrange(1, 1000)}"
    if form == 1:
        return f"{letters(2)}{r.randrange(1, 10)}-{letters(2)}"
    if form == 2:
        return f"{r.randrange(10, 9999)}-{letters(r.choice((2, 3)))}"
    return f"{letters(3)}-{r.randrange(1, 100)}{r.choice(L)}"
extra["Androsynth"] = take("Androsynth", generated(rng, androsynth))

# Arilou: soft, playful syllables (Fefaloo, Pinywiny, Tiptushi).
def arilou(r):
    on = ["f", "b", "t", "m", "p", "l", "w", "y", "d", "r", "n", "z", "ch", "sh"]
    vo = ["a", "e", "i", "o", "u", "oo", "ee", "ai", "ou", "y"]
    parts = [r.choice(on) + r.choice(vo) for _ in range(r.choice((2, 3, 3)))]
    if r.random() < 0.3:
        parts[-1] = parts[-1] + r.choice(["p", "l", "n", "y"])
    if r.random() < 0.15:
        first = parts[0]
        return (first + r.choice(vo) + "w" + first[1:]).capitalize()
    return "".join(parts).capitalize()
extra["Arilou"] = take("Arilou", generated(rng, arilou))

# Chenjesu: buzzing crystal sounds (Kzzakk, Tzrrow, Vziziz).
def chenjesu(r):
    on = ["Kz", "Tz", "Vz", "Bz", "Pz", "Fz", "Zz", "Zx", "Krr", "Brr", "Trr", "Hmm", "Zr", "Vr", "Gz"]
    mid = ["a", "i", "o", "aa", "zi", "ri", "ra", "zz", "rr", ""]
    end = ["kk", "zz", "rak", "ap", "ow", "iz", "mm", "rt", "zk", "kz", "rrz", "nz", "x", "pt"]
    return r.choice(on) + r.choice(mid) + r.choice(end)
extra["Chenjesu"] = take("Chenjesu", generated(rng, chenjesu))

# Chmmr: consonants only (Mnzgk, Chzrmn, Bzztrm).
def chmmr(r):
    cons = "mnzrktqbvsprhgf"
    first = r.choice(["M", "Ch", "B", "Z", "T", "K", "V", "Q", "R", "S", "F", "P", "Kz", "Tz", "Mr", "Zr"])
    return first + "".join(r.choice(cons) for _ in range(r.choice((3, 4, 4, 5))))
extra["Chmmr"] = take("Chmmr", generated(rng, chmmr))

# Druuge: always a doubled vowel (Tuuga, Siinur, Kaapo).
def druuge(r):
    cons = ["t", "s", "k", "j", "p", "f", "m", "z", "b", "d", "g", "l", "n", "v", "h", "r"]
    vv = ["aa", "ee", "ii", "oo", "uu"]
    v = ["a", "o", "u", "i", "e"]
    form = r.randrange(4)
    c = lambda: r.choice(cons)
    if form == 0:
        name = c() + r.choice(vv) + c() + r.choice(v)
    elif form == 1:
        name = c() + r.choice(vv) + c() + r.choice(v) + r.choice(["r", "l", "n", "rd"])
    elif form == 2:
        name = c() + r.choice(v) + c() + r.choice(vv) + r.choice(["", "r", "l", "n"])
    else:
        name = c() + r.choice(vv) + r.choice(["gl", "ld", "rd", "mp", "nt", "d", "l"])
    return name.capitalize()
extra["Druuge"] = take("Druuge", generated(rng, druuge))

# Earthling: spacefaring captains of fiction and of every nation on Earth.
extra["Earthling"] = take("Earthling", """
Archer Sisko Picard Janeway Pike Hunt Kane Dallas Apollo Starbuck Hornblower Aubrey
Nemo Ahab Bligh Drake Cook Magellan
Shepard Yang Wang Liu Chen Nakamura Tanabe Sato
Okafor Adeyemi Mensah Diallo Kariuki Haile Silva Costa Pereira Moreau Dubois Laurent
Schmidt Weber Novak Kowalski Horvat Petrov Volkov Ivanova Larsen Nyberg Lindqvist
Murphy Byrne Walsh MacLeod Evans Hughes Garcia Ruiz Torres Rivera Moreno Herrera Rossi
Bianchi Conti Kaya Demir Haddad Nasser Khan Patel Sharma Gupta Singh Iyer Rahman Tan
Lim Nguyen Tran Pham Kim Park Cho Mahone Corso Ventura Dagger Sterling Ford Calloway
Fairweather Holloway Quill Rook Stark Vance Wolfe Blackwood
""".split())

# Ilwrath: menacing names (Gorgon, Taragon, Rogash, Manglor).
def ilwrath(r):
    on = ["G", "K", "T", "B", "D", "R", "V", "Z", "M", "Sk", "Gr", "Dr", "Thr", "Vr", "Zh", "Kr", "Bl"]
    mid = ["or", "ar", "ag", "ra", "yg", "al", "ul", "og", "ur", "ak", "az", "ol", "ir"]
    end = ["gon", "gash", "rak", "gor", "zar", "lor", "gak", "rog", "ash", "goth", "mar", "kul", "grim", "zog", "dor"]
    return r.choice(on) + r.choice(mid) + r.choice(end)
extra["Ilwrath"] = take("Ilwrath", generated(rng, ilwrath))

# Kohr-Ah: Death and a prime, as UQM's.
primes = [p for p in range(2, 1000) if all(p % d for d in range(2, int(p ** 0.5) + 1))]
extra["KohrAh"] = take("KohrAh", [f"Death {p}" for p in primes], rng=random.Random(83))

# Ur-Quan: Lord and a number, as UQM's.
extra["KzerZa"] = take("KzerZa", [f"Lord {n}" for n in range(1, 1000)], rng=random.Random(999))

# Melnorme: colours.
extra["Melnorme"] = take("Melnorme", """
Azure Teal Ochre Sienna Indigo Violet Lilac Coral Amber Jade Olive Scarlet Russet
Saffron Taupe Sepia Vermilion Cobalt Cyan Ivory Ecru Khaki Maroon Ruby Topaz Emerald
Sapphire Cerulean Turquoise Lavender Periwinkle Chartreuse Vermeil Carmine Mulberry
Plum Lime Mint Sage Mustard Peach Apricot Salmon Rose Blush Burgundy Claret Wine
Cinnabar Copper Bronze Brass Gold Silver Pewter Slate Ash Charcoal Ebony Jet Pearl
Cream Bone Sand Tan Fawn Rust Brick Henna Indigoish Greenish Pinkish Bluegreen Tealish
Goldish Rosy Bronzy Silvery Smoky Dusky Sky Navy Ultramarine Viridian Celadon Aubergine
""".split())

# Mmrnmhrm: hyphenated syllables (Qir-nha, Rrma-hrn).
def mmrnmhrm(r):
    first = ["Qir", "Jhe", "Qua", "Mn", "Nrna", "Um", "Hm", "Rrma", "Jra", "Ur", "Mrm", "Hmr", "Nhuh", "Hrnm", "Qna", "Mhr", "Rhu", "Jnu", "Nma", "Hra"]
    second = ["nha", "qir", "rhna", "quah", "mha", "hrh", "nhuh", "hrn", "nr", "mfrs", "na", "mhr", "hun", "hm", "qua", "rrm", "jhe", "mnu", "hra", "nqi"]
    return r.choice(first) + "-" + r.choice(second)
extra["Mmrnmrhm"] = take("Mmrnmrhm", generated(rng, mmrnmhrm))

# Mycon: squelching sounds (Blort, Shlupp, Sploozo).
def mycon(r):
    on = ["Bl", "Gl", "Pl", "Shl", "Spl", "Sl", "Fl", "Gr", "Z", "Y", "Ch", "Sn", "Sq", "Gw", "Fw", "Bw"]
    vo = ["o", "u", "oo", "ui", "a", "i", "oi"]
    end = ["rt", "sh", "pp", "b", "rk", "ff", "mp", "g", "lch", "nk", "rp", "zz", "bb", "rg", "sk"]
    name = r.choice(on) + r.choice(vo) + r.choice(end)
    if r.random() < 0.25:
        name += r.choice(["o", "y", "le", "er"])
    return name
extra["Mycon"] = take("Mycon", generated(rng, mycon))

# Orz: *words*.
extra["Orz"] = take("Orz", ["*" + w + "*" for w in """
Bubble Splash Giggle Swimmer Jumper Sparkle Floaty Tickle Slippy Noisy Sleepy Shiny
Salty Bouncy Drippy Frothy Wiggle Fishy Sticky Fizzy Soggy Tumble Puddle Ripple
Noodle Spinner Dreamer Diver Gurgle Squishy Wobble Swirly Funny Lumpy Crunchy Tasty
Sniffer Hopper Twirly Glowy Bubbly Splishy Fancy Silly Party Bigfun Waver
Flapper Slider Dripper Paddle Kicker Floater Sinker Rocker Roller Bumper Thumper
Dazzle Sunny Rainy Windy Cloudy Foggy Frosty Toasty Sweet Sour Spicy Smooth Rumble Happier
Hiccup Sneeze Yawner Snorer Chuckle Cheery Chirpy Jolly Merry Lucky Zippy Skipper
Hugger Cuddle Snuggle Pickle Muffin Biscuit Sprinkle Gumdrop Jellyfun Bluebig
""".split()], check=True)

# Pkunk: birds and bird talk.
extra["Pkunk"] = take("Pkunk", """
Robin Finch Wren Lark Sparrow Starling Magpie Gull Plover Heron Egret Kestrel Falcon
Hawk Osprey Puffin Toucan Parrot Macaw Budgie Canary Cardinal Oriole Tanager Bunting
Thrush Warbler Swift Swallow Martin Kite Condor Ibis Stork Crane Pelican Dodo Kiwi
Emu Rhea Petrel Tern Auk Loon Grebe Coot Snipe Curlew Dunlin Godwit Quail Grouse
Pheasant Peacock Pigeon Dove Linnet Siskin Redpoll Bulbul Myna Hornbill Kookaburra
Lorikeet Rosella Galah Kakapo Kea Weka Tui Squawk Chirpy Flappy Peeper Tweeter
Cheeper Warble Trill Chirrup Fluffy Feathers Beaky Plume Pinion Talon Nestor Hatchling
""".split())

# Shofixti: Japanese words.
extra["Shofixti"] = take("Shofixti", """
Mochi Ramen Udon Soba Tempura Miso Natto Wakame Nori Unagi Ebi Tamago Onigiri Bento
Yuzu Matcha Sakura Momiji Kaze Kumo Yama Kawa Umi Hoshi Tsuki Hikari Kaminari Arashi
Ronin Kendo Judo Sumo Origami Kabuki Haiku Tanuki Kitsune Tengu Kappa Daruma Kokeshi
Taiko Shamisen Koto Furin Gyoza Takoyaki Senbei Dango Shoyu Mirin Kombu Dashi
Teriyaki Tonkatsu Karaage Yakitori Sashimi Hamachi Maguro Ikura Saba Iwashi Hotate
Kani Tako Ika Kampai Ichigo Momo Nashi Ume Hachi Kuma Ryu Kame Usagi Neko Saru Tori
Hayabusa Taka Washi Inazuma Hanabi Tanabata Yukimi Kintaro Momotaro Issun Ninja
""".split())

# Spathi: nervous whimsy (Thwil, Pwappy, Snurfel, Fwiffo).
def spathi(r):
    on = ["Thw", "Pw", "Phw", "Wh", "Pl", "Sn", "Kw", "Pk", "Phl", "Bw", "Fw", "Gw", "Tw", "Sp", "Snw", "Fl"]
    vo = ["i", "a", "o", "u", "e", "ee", "oo"]
    end = ["ff", "b", "mp", "l", "p", "pp", "zz", "nk", "rf", "ndle", "mble", "ffle", "ppy", "ffy", "nkle", "bble", "rpo", "ffo", "bnik"]
    return r.choice(on) + r.choice(vo) + r.choice(end)
extra["Spathi"] = take("Spathi", generated(rng, spathi))

# Supox: plants.
extra["Supox"] = take("Supox", """
Fern Moss Clover Cactus Lichen Kelp Reed Rush Sedge Thyme Sage Basil Mint Tansy
Yarrow Burdock Laurel Holly Juniper Cedar Pine Spruce Willow Alder Birch Maple Rowan
Hazel Acorn Pod Seed Spore Petal Pollen Stamen Frond Tendril Vine Leaf Shoot Bulb
Tuber Rhizome Sapling Shrub Hedge Bracken Heather Gorse Broom Briar Tumbleweed
Dandelion Bluebell Foxglove Lupin Tulip Lotus Lily Orchid Iris Aster Daisy Primrose
Sorrel Chicory Fennel Dill Chive Leek Gourd Melon Bamboo Palm Sequoia Baobab Mangrove
Cypress Yew Elm Oak Beech Larch Cattail Pumpkin Nettle Sprig Catkin
""".split())

# Syreen: given names, many from the stars and old stories.
extra["Syreen"] = take("Syreen", """
Aria Selene Lyra Vega Nova Astra Calla Kira Nadia Amara Zara Freya Ingrid Sigrid
Yara Leila Noor Mei Yuki Anya Vesna Mila Zora Lena Nina Rhea Thea Iris Juno Diana
Vera Sonja Elena Marisol Paloma Luz Inez Carmen Rosa Ines Esme Cora Nell Mae Ruby
Opal Pearl Sable Raven Skye Electra Andromeda Cassia Calypso Circe Penelope Ariadne
Phaedra Valeria Livia Octavia Aurelia Lucia Bianca Gemma Sofia Kaia Talia Aisha Imani
Zuri Nia Ayla Ilsa Greta Astrid Liv Saga Maren Elin Kaya Nyla Selma Tamsin Wren Briar
Solenne Estelle Stella Aurora Celeste Ondine Morgana
""".split())

# Thraddash: grunts (Dthunk, Bronk, Grulk, Whumps).
def thraddash(r):
    on = ["Dth", "Br", "Zn", "Mn", "Gr", "Hr", "Kn", "Dg", "Kw", "Fk", "Pd", "Wh", "Sm", "Bl", "Gl", "Kr", "Zr", "Dhr", "Thr", "Bdr"]
    vo = ["u", "o", "a"]
    end = ["nk", "mp", "lk", "rg", "lg", "nt", "mph", "rk", "ng", "rt", "lp", "mps", "nks", "rnk", "lch"]
    return r.choice(on) + r.choice(vo) + r.choice(end)
extra["Thraddash"] = take("Thraddash", generated(rng, thraddash))

# Umgah: apostrophes (Julg'ka, Gibj'o, Ei'Ei'o).
def umgah(r):
    on = ["J", "G", "B", "O", "Gw", "Ch", "Zn", "Kw", "Br", "Pr", "K", "Ch", "Gl", "Wh", "Z"]
    vo = ["u", "i", "a", "e", "o", "ee", "oo"]
    co = ["lg", "bj", "gk", "p", "z", "rk", "wz", "b", "g", "k", "m", "rb", "lp", "dj"]
    tail = ["ka", "o", "i", "e", "he", "ef", "ow", "u", "a", "oo", "ip", "uk", "ba"]
    return r.choice(on) + r.choice(vo) + r.choice(co) + "'" + r.choice(tail)
extra["Umgah"] = take("Umgah", generated(rng, umgah))

# Utwig: soft names (Endo, Vermi, Snoon, Jujuby).
def utwig(r):
    on = ["", "V", "M", "N", "S", "D", "Fr", "Kr", "L", "Sn", "Th", "J", "Er", "Pl", "Gr", "Wh"]
    vo = ["e", "u", "a", "o", "i", "uu", "oo"]
    mid = ["nd", "rm", "nn", "t", "rg", "m", "n", "sk", "l", "st", "r", "j", "b"]
    end = ["o", "i", "y", "er", "a", "on", "or", "u", "og", "ob", "en"]
    name = r.choice(on) + r.choice(vo) + r.choice(mid) + r.choice(end)
    return name.capitalize()
extra["Utwig"] = take("Utwig", generated(rng, utwig))

# VUX: three capitals (ZIK, PUZ, ZRN).
def vux(r):
    c1 = "ZPVYDFNKRGBTXQ"
    v = "IUOEA"
    c2 = "KZPTXGFBNMRL"
    if r.random() < 0.15:
        return r.choice(c1) + r.choice("RNLZ") + r.choice(c2)
    return r.choice(c1) + r.choice(v) + r.choice(c2)
extra["Vux"] = take("Vux", generated(rng, vux))

# Yehat: ?eep-eep, then ?eek-eek.
onsets = ["C", "D", "K", "S", "X", "Qu", "Bl", "Br", "Ch", "Cl", "Cr", "Dr", "Dw", "Fl", "Fr",
          "Gl", "Gr", "Gw", "Kl", "Kr", "Kw", "Ph", "Pl", "Pr", "Sh", "Sk", "Sl", "Sn", "Sp", "St",
          "Sw", "Th", "Tr", "Tw", "Vr", "Wh", "Wr", "Zh", "Zw", "Chr", "Phr", "Scr", "Shr", "Skr",
          "Spl", "Spr", "Squ", "Str", "Thr", "Bw", "Fw", "Kn", "Tz"]
singles = ["H", "F", "R", "Y", "B", "E", "M", "T", "J", "L", "P", "W", "V", "G", "Z", "N"]
yehat = [o + "eep-eep" for o in onsets] + [o + "eek-eek" for o in singles + onsets]
extra["Yehat"] = take("Yehat", yehat)

# ZoqFotPik: doubled syllables (NikNak, TikTak, ZipZak).
def zoq(r):
    c = "NFDZPTMSRBGKLVJ"
    end = "kptgdnzsm"
    a, b = r.choice(c), r.choice(c)
    e = r.choice(end)
    v1, v2 = r.choice("iiuo"), r.choice("aoa")
    if r.random() < 0.5:
        b = a
    return f"{a}{v1}{e}{b}{v2}{r.choice(end) if r.random() < 0.3 else e}"
extra["ZoqFotPik"] = take("ZoqFotPik", generated(rng, zoq))

# The user's own names are kept as they are in the file being replaced.
user = {}
if os.path.exists(out_path):
    with open(out_path, encoding="utf-8") as fh:
        user = {ship: lists.get("user", []) for ship, lists in json.load(fh).items()}

# Slylandro: every probe is 2418-B.
data = {}
for ship in SOURCES:
    starai = [] if ship == "Slylandro" else extra[ship][len(uqm[ship]):]
    data[ship] = {"uqm": uqm[ship], "user": user.get(ship, []), "StarAI": starai}

with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("{\n")
    rows = []
    for ship, lists in data.items():
        rows.append(
            f'  {json.dumps(ship)}: {{\n'
            + ",\n".join(
                f'    "{key}": {json.dumps(lists[key], ensure_ascii=False)}'
                for key in ("uqm", "user", "StarAI")
            )
            + "\n  }"
        )
    fh.write(",\n".join(rows))
    fh.write("\n}\n")
for ship, lists in data.items():
    print(f"{ship} ({len(lists['uqm'])}+{len(lists['StarAI'])}): {' '.join(lists['StarAI'])}")
