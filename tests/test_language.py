# SPDX-License-Identifier: MIT
"""Offline output-language detection. Every sample is written for this file."""

from __future__ import annotations

import importlib
import logging
from typing import TYPE_CHECKING

from docsummarizer import language
from docsummarizer.language import LANGUAGE_NAMES, TRADITIONAL_CHINESE, detect_language
from docsummarizer.model_manager import LANGUAGE_AUTO, OUTPUT_LANGUAGES

if TYPE_CHECKING:
    from collections.abc import Callable

    import pytest

_LOG = logging.getLogger(__name__)

SIMPLIFIED = (
    "这个村子在一条长长的河边。每天早上，村里的人们从家门口走到河边去洗衣服，"
    "然后回来准备早饭。孩子们放学后常常来这里听老人说话，记下他们讲的故事，"
    "还会把听到的话写在书上。到了秋天，东边的集市开门，大家都会过来买书、买布，"
    "也会坐车去看远处的山。时间过得很快，这样的生活一年一年地变化着。"
    "河边的老人们说，这条河从来没有停过，村子也一直在这里。大家都很喜欢这个地方。"
)
TRADITIONAL = (
    "這個村子在一條長長的河邊。每天早上，村裡的人們從家門口走到河邊去洗衣服，"
    "然後回來準備早飯。孩子們放學後常常來這裡聽老人說話，記下他們講的故事，"
    "還會把聽到的話寫在書上。到了秋天，東邊的集市開門，大家都會過來買書、買布，"
    "也會坐車去看遠處的山。時間過得很快，這樣的生活一年一年地變化著。"
    "河邊的老人們說，這條河從來沒有停過，村子也一直在這裡。大家都很喜歡這個地方。"
)

SAMPLES: dict[str, str] = {
    "English": (
        "The village of Olmbrook lies on the bend of a slow green river. Every Saturday the "
        "farmers carry their apples and cheese across the old stone bridge to the market square. "
        "In the evening the children sit on the bank and watch the boats drift past the mill. "
        "Nobody remembers when the market began, but everyone agrees it has never been missed."
    ),
    "Chinese": SIMPLIFIED,
    TRADITIONAL_CHINESE: TRADITIONAL,
    "Spanish": (
        "El pueblo de Olmbrook está junto a un río tranquilo que cruza el valle. Cada sábado los "
        "campesinos llevan sus manzanas y sus quesos al mercado de la plaza. Por la tarde los "
        "niños se sientan en la orilla y miran pasar las barcas cerca del molino. Nadie recuerda "
        "cuándo empezó el mercado, pero todos dicen que nunca ha faltado un solo sábado."
    ),
    "French": (
        "Le village d'Olmbrook se trouve au bord d'une rivière lente et verte. Chaque samedi, "
        "les paysans portent leurs pommes et leurs fromages au marché de la place. Le soir, les "
        "enfants s'assoient sur la rive et regardent passer les bateaux près du moulin. Personne "
        "ne se souvient du début du marché, mais tout le monde dit qu'il n'a jamais manqué."
    ),
    "German": (
        "Das Dorf Olmbrook liegt an einer langsamen grünen Flussbiegung. Jeden Samstag tragen "
        "die Bauern ihre Äpfel und ihren Käse über die alte Steinbrücke zum Marktplatz. Am Abend "
        "sitzen die Kinder am Ufer und schauen den Booten nach, die an der Mühle vorbeitreiben. "
        "Niemand weiß mehr, wann der Markt begann, aber alle sagen, dass er nie ausgefallen ist."
    ),
    "Portuguese": (
        "A aldeia de Olmbrook fica junto a um rio lento e verde que atravessa o vale. Todos os "
        "sábados os agricultores levam as suas maçãs e os seus queijos para o mercado da praça. "
        "À tarde as crianças sentam-se na margem e veem os barcos passar perto do moinho. "
        "Ninguém se lembra de quando o mercado começou, mas todos dizem que nunca faltou."
    ),
    "Italian": (
        "Il villaggio di Olmbrook si trova sulla riva di un fiume lento e verde. Ogni sabato i "
        "contadini portano le loro mele e i loro formaggi al mercato della piazza. La sera i "
        "bambini si siedono sulla sponda e guardano le barche che passano vicino al mulino. "
        "Nessuno ricorda quando sia cominciato il mercato, ma tutti dicono che non è mai mancato."
    ),
    "Dutch": (
        "Het dorp Olmbrook ligt aan een bocht van een trage groene rivier. Elke zaterdag dragen "
        "de boeren hun appels en hun kaas over de oude stenen brug naar het marktplein. 's "
        "Avonds zitten de kinderen aan de oever en kijken ze naar de boten die langs de molen "
        "drijven. Niemand weet nog wanneer de markt begon, maar iedereen zegt dat hij nooit "
        "is overgeslagen."
    ),
    "Polish": (
        "Wieś Olmbrook leży nad zakolem wolno płynącej zielonej rzeki. W każdą sobotę rolnicy "
        "niosą swoje jabłka i sery przez stary kamienny most na rynek. Wieczorem dzieci siadają "
        "na brzegu i patrzą na łodzie, które płyną obok młyna. Nikt nie pamięta, kiedy zaczął "
        "się targ, ale wszyscy mówią, że nigdy go nie odwołano."
    ),
    "Russian": (
        "Деревня Олмбрук стоит на изгибе медленной зелёной реки. Каждую субботу крестьяне несут "
        "свои яблоки и сыр через старый каменный мост на рыночную площадь. Вечером дети сидят "
        "на берегу и смотрят, как лодки проплывают мимо мельницы. Никто не помнит, когда "
        "начался рынок, но все говорят, что его никогда не отменяли."
    ),
    "Ukrainian": (
        "Село Олмбрук лежить на вигині повільної зеленої річки. Щосуботи селяни несуть свої "
        "яблука та сир через старий кам'яний міст на ринкову площу. Увечері діти сидять на "
        "березі й дивляться, як човни пропливають повз млин. Ніхто не пам'ятає, коли почався "
        "ринок, але всі кажуть, що його ніколи не скасовували."
    ),
    "Turkish": (
        "Olmbrook köyü, yavaş akan yeşil bir nehrin kıvrımında bulunur. Her cumartesi çiftçiler "
        "elmalarını ve peynirlerini eski taş köprüden geçirerek pazar meydanına taşır. Akşamları "
        "çocuklar nehir kıyısına oturur ve değirmenin yanından geçen kayıkları izler. Pazarın ne "
        "zaman başladığını kimse hatırlamıyor, ama herkes onun hiç kaçırılmadığını söylüyor."
    ),
    "Arabic": (
        "تقع قرية أولمبروك على منعطف نهر أخضر بطيء الجريان. في كل يوم سبت يحمل المزارعون "
        "التفاح والجبن عبر الجسر الحجري القديم إلى ساحة السوق. وفي المساء يجلس الأطفال على "
        "ضفة النهر ويشاهدون القوارب وهي تمر بجانب الطاحونة.\n\n"
        "لا أحد يتذكر متى بدأ السوق، لكن الجميع يقولون إنه لم يتوقف أبدا. يأتي الناس من القرى "
        "المجاورة لشراء الخبز والعسل والصوف، ويتبادلون الأخبار تحت أشجار الزيتون. وعندما "
        "يحل الشتاء يجتمع أهل القرية في البيوت ويروون القصص القديمة عن النهر والسوق."
    ),
    "Hindi": (
        "ओल्मब्रुक गाँव एक धीमी हरी नदी के मोड़ पर बसा है। हर शनिवार किसान अपने सेब और पनीर "
        "पुराने पत्थर के पुल से होकर बाज़ार के चौक तक ले जाते हैं। शाम को बच्चे नदी के किनारे "
        "बैठते हैं और चक्की के पास से गुज़रती नावों को देखते हैं। किसी को याद नहीं कि बाज़ार "
        "कब शुरू हुआ, लेकिन सब कहते हैं कि यह कभी बंद नहीं हुआ।"
    ),
    "Japanese": (
        "オルムブルック村は、ゆっくり流れる緑の川のほとりにあります。毎週土曜日になると、"
        "農家の人たちはりんごやチーズを持って古い石の橋を渡り、市場の広場へ向かいます。"
        "夕方になると、子どもたちは川岸に座って、水車小屋のそばを通る小舟をながめています。"
        "市場がいつ始まったのかは誰も覚えていませんが、一度も休んだことはないと言われています。"
        "川の水はいつも冷たく、夏には子どもたちが足をひたして遊びます。"
    ),
    "Korean": (
        "올름브룩 마을은 천천히 흐르는 푸른 강의 굽이에 자리 잡고 있습니다. 토요일마다 농부들은 "
        "사과와 치즈를 들고 오래된 돌다리를 건너 시장 광장으로 갑니다. 저녁이 되면 아이들은 "
        "강가에 앉아 방앗간 옆을 지나가는 배들을 바라봅니다. 시장이 언제 시작되었는지 아무도 "
        "기억하지 못하지만, 모두들 한 번도 빠진 적이 없다고 말합니다."
    ),
    "Vietnamese": (
        "Làng Olmbrook nằm bên khúc quanh của một dòng sông xanh chảy chậm. Mỗi thứ bảy, những "
        "người nông dân mang táo và pho mát qua cây cầu đá cũ để đến quảng trường chợ. Buổi "
        "tối, trẻ em ngồi trên bờ sông và ngắm những chiếc thuyền trôi qua cối xay. Không ai "
        "nhớ chợ bắt đầu từ khi nào, nhưng mọi người đều nói rằng chợ chưa bao giờ bị bỏ lỡ."
    ),
}

CREDITS_LINE = "Translated by the Olmbrook village archive, second edition.\n"

CODE = """def parse_rows(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            key, value = line.split("=")
            yield key.strip(), int(value)
"""

ENGLISH_SENTENCES = (
    "The ferry leaves the eastern landing at seven and returns before the bells ring noon. ",
    "Fishermen mend their nets on the jetty while gulls quarrel over the scraps. ",
    "A narrow lane climbs from the river past the bakery and the blacksmith's yard. ",
    "Every spring the meadow floods and the cattle are moved to the higher pasture. ",
    "The schoolteacher keeps a ledger of every flood since her grandfather's time. ",
    "Travellers often stop at the inn to ask which road leads over the northern hills. ",
)
GERMAN_SENTENCES = (
    "Die Fähre legt um sieben Uhr am östlichen Steg ab und kehrt vor dem Mittagsläuten zurück. ",
    "Die Fischer flicken ihre Netze auf dem Steg, während die Möwen um die Reste streiten. ",
    "Eine schmale Gasse führt vom Fluss an der Bäckerei und der Schmiede vorbei bergauf. ",
    "Jedes Frühjahr überschwemmt der Fluss die Wiese, und das Vieh wird auf die Höhe getrieben. ",
    "Die Lehrerin führt ein Buch über jedes Hochwasser seit der Zeit ihres Großvaters. ",
    "Reisende halten oft im Gasthaus und fragen, welcher Weg über die nördlichen Hügel führt. ",
)


def _rotated(sentences: tuple[str, ...], length: int) -> str:
    """``length`` chars of ``sentences`` repeated in turn."""
    block = "".join(sentences)
    return (block * (length // len(block) + 1))[:length]


CASES: list[tuple[str, str, str | None]] = [
    *((f"sample-{name}", text, name) for name, text in SAMPLES.items()),
    ("en-line-de-body", CREDITS_LINE + SAMPLES["German"], "German"),
    ("short", "Hello from the river bank.", None),
    ("code", CODE, None),
    (
        "long-en-front",
        _rotated(ENGLISH_SENTENCES, 25_000) + _rotated(GERMAN_SENTENCES, 50_000),
        "German",
    ),
]


def test_detector_cases() -> None:
    """Catches: dropping the 0.9 floor, the zh script rule or a name-table code.

    Without the floor, code reads as English; without the script rule, Traditional reads as
    Chinese.
    """
    _LOG.info("detector cases: %s", len(CASES))
    assert len(CASES) > 0
    for case_id, text, expected in CASES:
        assert detect_language(text) == expected, case_id


class _Spy:
    """Records every text the identifier is asked to classify."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def classify(self, text: str) -> tuple[str, float]:
        self.texts.append(text)
        return "en", 1.0


def test_long_text_is_classified_in_three_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches: windows dropped or off by one at the 60,000 boundary."""
    spy = _Spy()
    monkeypatch.setattr(language, "_identifier", lambda: spy)

    whole = _rotated(ENGLISH_SENTENCES, 60_000)
    assert detect_language(whole) == "English"
    assert spy.texts == [whole]

    longer = _rotated(ENGLISH_SENTENCES, 30_000) + _rotated(GERMAN_SENTENCES, 30_001)
    assert detect_language(longer) == "English"
    windowed = spy.texts[1]
    mid = len(longer) // 2 - 10_000
    assert len(windowed) == 60_002
    assert windowed.startswith(longer[:20_000])
    assert windowed.endswith(longer[-20_000:])
    assert windowed == "\n".join((longer[:20_000], longer[mid : mid + 20_000], longer[-20_000:]))


def test_identifier_loads_once_and_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches: the identifier built at import time, or rebuilt on every call."""
    from py3langid.langid import LanguageIdentifier

    original: Callable[..., LanguageIdentifier] = LanguageIdentifier.from_model_file
    calls: list[str] = []

    def counting(model_file: str, *, norm_probs: bool = False) -> LanguageIdentifier:
        calls.append(model_file)
        return original(model_file, norm_probs=norm_probs)

    language._identifier.cache_clear()
    try:
        monkeypatch.setattr(LanguageIdentifier, "from_model_file", counting)
        _ = importlib.reload(language)
        assert calls == []
        assert language.detect_language(SAMPLES["German"]) == "German"
        assert language.detect_language(SAMPLES["French"]) == "French"
        assert len(calls) == 1
    finally:
        language._identifier.cache_clear()


def test_picker_names_are_detector_names() -> None:
    """Catches: a picker name the detector never returns, so auto and explicit disagree."""
    detector = set(LANGUAGE_NAMES.values()) | {TRADITIONAL_CHINESE}
    picker = [name for name in OUTPUT_LANGUAGES if name != LANGUAGE_AUTO]
    _LOG.info("picker %s, detector %s", len(OUTPUT_LANGUAGES), len(detector))
    assert picker
    assert detector
    assert [name for name in picker if name not in detector] == []
    assert OUTPUT_LANGUAGES.index("Traditional Chinese") == OUTPUT_LANGUAGES.index("Chinese") + 1
