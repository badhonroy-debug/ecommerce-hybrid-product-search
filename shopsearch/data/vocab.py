"""Fixed vocabulary for the synthetic catalog: fictional brands, categories, attributes, synonyms.

All brand names are invented. Subcategory ``key`` is the canonical plural used in queries and
labels; ``noun`` is the singular used in titles; ``synonyms`` never appear in titles or tags but
may appear in descriptions. ``QUERY_SYNONYMS`` are held out entirely: they never appear anywhere
in that subcategory's catalog text and are used only by synonym queries.

Formatting placeholders in AttrSpec strings: ``{v}`` = raw value, ``{V}`` = title-cased value.
Falsy values (False, 0) produce no title fragment, query phrase or description sentence.
Title fragments starting with "with " or "for " are placed after the noun.
"""

from __future__ import annotations

from dataclasses import dataclass

from shopsearch.models import AttributeValue


@dataclass(frozen=True)
class AttrSpec:
    name: str
    values: tuple[AttributeValue, ...]
    title: str | None = None
    query: str | None = None
    desc: str | None = None


@dataclass(frozen=True)
class SubcategorySpec:
    key: str
    category: str
    noun: str
    synonyms: tuple[str, ...]
    attrs: tuple[AttrSpec, ...]
    variant: AttrSpec
    price: tuple[float, float]
    features: tuple[str, ...]
    uses: tuple[str, ...]


@dataclass(frozen=True)
class Brand:
    name: str
    code: str
    categories: tuple[str, ...]


def flag(name: str, title: str | None, query: str | None, desc: str | None = None) -> AttrSpec:
    return AttrSpec(name, (True, False), title, query, desc)


def pick(
    name: str,
    values: tuple[AttributeValue, ...],
    title: str | None = None,
    query: str | None = None,
    desc: str | None = None,
) -> AttrSpec:
    return AttrSpec(name, values, title, query, desc)


def colors(*values: str) -> AttrSpec:
    return AttrSpec("color", values, title=", {V}", query="{v}")


def sizes(*values: str) -> AttrSpec:
    return AttrSpec("size", values, title=" - Size {v}", query="size {v}")


CATEGORY_CODES: dict[str, str] = {
    "electronics": "ELE",
    "computer accessories": "CMP",
    "home & kitchen": "HOM",
    "furniture": "FUR",
    "apparel": "APP",
    "sports": "SPT",
    "beauty": "BTY",
}

# Model-number styles per category: "code" = MX-400, "pro" = Pro 3S, "line" = Summit 12.
MODEL_STYLES: dict[str, tuple[str, ...]] = {
    "electronics": ("code", "pro"),
    "computer accessories": ("code",),
    "home & kitchen": ("pro", "line"),
    "furniture": ("line",),
    "apparel": ("line",),
    "sports": ("line", "code"),
    "beauty": ("line",),
}
PRO_WORDS: tuple[str, ...] = ("Pro", "Air", "Max", "Ultra", "Lite", "Neo")
LINE_NAMES: tuple[str, ...] = (
    "Oslo", "Aria", "Bergen", "Halden", "Tundra", "Summit", "Ridge", "Harbor", "Cascade",
    "Willow", "Ember", "Juniper", "Atlas", "Vista", "Haven", "Sierra", "Nimbus", "Breeze",
    "Coral", "Drift",
)  # fmt: skip

BRANDS: tuple[Brand, ...] = (
    Brand("Nordwave", "NRD", ("electronics", "computer accessories")),
    Brand("Kelvra", "KLV", ("electronics", "computer accessories")),
    Brand("Auralis", "AUR", ("electronics",)),
    Brand("Voltix", "VLT", ("electronics", "computer accessories")),
    Brand("Pixendo", "PXD", ("computer accessories", "electronics")),
    Brand("Brewhaven", "BRW", ("home & kitchen",)),
    Brand("Copperleaf", "CPL", ("home & kitchen",)),
    Brand("Thermora", "THM", ("home & kitchen", "sports")),
    Brand("Ovenly", "OVN", ("home & kitchen",)),
    Brand("Lumberly", "LMB", ("furniture",)),
    Brand("Oakhaven", "OAK", ("furniture",)),
    Brand("Restwell", "RST", ("furniture",)),
    Brand("Northpine", "NPN", ("apparel", "sports")),
    Brand("Driftline", "DRF", ("apparel",)),
    Brand("Stridewell", "STW", ("sports", "apparel")),
    Brand("Peakform", "PKF", ("sports",)),
    Brand("Trailcrest", "TRC", ("sports", "apparel")),
    Brand("Glowmere", "GLW", ("beauty",)),
    Brand("Sereno", "SRN", ("beauty",)),
    Brand("Purelis", "PRL", ("beauty",)),
)

_WIRELESS = flag("wireless", "Wireless", "wireless", "A Bluetooth connection keeps it cable-free.")

SUBCATEGORIES: tuple[SubcategorySpec, ...] = (
    # ------------------------------------------------------------------ electronics
    SubcategorySpec(
        "headphones", "electronics", "Headphones", ("headset", "cans"),
        (
            _WIRELESS,
            flag("noise_cancelling", "Noise-Cancelling", "noise cancelling",
                 "Active noise cancellation fades out engines, traffic and chatter."),
            pick("battery_hours", (20, 30, 40, 60), None, "{v} hour battery",
                 "Battery lasts up to {v} hours on a charge."),
        ),
        colors("black", "white", "navy", "silver"), (29, 349),
        ("Memory-foam cushions stay comfortable through long listening sessions.",
         "Folds flat to slip into a bag.",
         "Tuned drivers deliver deep bass and clear vocals."),
        ("for music on the go", "for calls and podcasts"),
    ),
    SubcategorySpec(
        "speakers", "electronics", "Speaker", ("loudspeaker", "sound system"),
        (
            flag("portable", "Portable", "portable", "A built-in strap makes it easy to carry."),
            flag("waterproof", "Waterproof", "waterproof",
                 "Rated IPX7, it shrugs off splashes and pool-side spills."),
            pick("watts", (10, 20, 40, 80), "{v}W", "{v} watt",
                 "Puts out {v} watts of room-filling sound."),
        ),
        colors("black", "blue", "red", "gray"), (25, 299),
        ("Pairs with two phones at once.", "Rich sound fills a living room.",
         "Rubberized housing survives drops."),
        ("for parties and backyard evenings", "for listening around the house"),
    ),
    SubcategorySpec(
        "monitors", "electronics", "Monitor", ("screen",),
        (
            pick("screen_size_in", (24, 27, 32, 34), None, "{v} inch"),
            pick("resolution", ("1080p", "1440p", "4K"), "{v}", "{v}",
                 "A {v} panel keeps text and images crisp."),
            pick("refresh_hz", (60, 144, 165), "{v}Hz", "{v}hz",
                 "A {v}Hz refresh rate keeps motion smooth."),
        ),
        colors("black", "white"), (129, 899),
        ("Thin bezels suit multi-screen setups.", "The stand tilts and swivels.",
         "Low blue-light mode is easier on the eyes."),
        ("for work and gaming", "for photo editing and spreadsheets"),
    ),
    SubcategorySpec(
        "smartwatches", "electronics", "Smartwatch",
        ("activity tracker", "wearable"),
        (
            flag("gps", "GPS", "gps", "Built-in GPS maps your route without a phone."),
            flag("waterproof", "Water-Resistant", "waterproof",
                 "Swim-proof to 50 meters."),
            pick("battery_days", (2, 7, 14), None, "{v} day battery",
                 "Runs for {v} days between charges."),
        ),
        colors("black", "silver", "rose gold", "green"), (79, 449),
        ("Tracks heart rate, sleep and steps.", "Shows texts and calendar alerts on the wrist.",
         "Interchangeable bands click on in seconds."),
        ("for workouts and everyday wear", "for training and sleep tracking"),
    ),
    SubcategorySpec(
        "power banks", "electronics", "Power Bank",
        ("portable charger",),
        (
            pick("capacity_mah", (10000, 20000, 26800), "{v}mAh", "{v}mah",
                 "A {v}mAh cell refills a phone several times."),
            flag("fast_charging", "Fast-Charging", "fast charging",
                 "Fast charging tops up a phone to half in about 30 minutes."),
            flag("usb_c", "USB-C", "usb-c"),
        ),
        colors("black", "white", "blue"), (19, 99),
        ("Charges two devices at once.", "An LED gauge shows the remaining charge.",
         "Small enough for a jacket pocket."),
        ("for travel and long days away from an outlet", "for camping and commutes"),
    ),
    # ------------------------------------------------------------------ computer accessories
    SubcategorySpec(
        "mice", "computer accessories", "Mouse", ("computer mouse",),
        (
            _WIRELESS,
            flag("ergonomic", "Ergonomic", "ergonomic",
                 "A sculpted, hand-filling shape eases wrist strain during marathon sessions."),
            pick("dpi", (800, 1600, 4000, 16000), "{v} DPI", "{v} dpi"),
            flag("silent_clicks", "Silent", "silent",
                 "Hushed switches make clicks nearly inaudible."),
        ),
        colors("black", "white", "gray"), (12, 129),
        ("Glides smoothly on most surfaces.", "Programmable side buttons speed up shortcuts.",
         "Plug-and-play setup on Windows and macOS."),
        ("for office work", "for gaming and design"),
    ),
    SubcategorySpec(
        "keyboards", "computer accessories", "Keyboard", ("typing deck",),
        (
            _WIRELESS,
            flag("mechanical", "Mechanical", "mechanical",
                 "Mechanical switches give every keystroke a crisp, tactile feel."),
            flag("backlit", "Backlit", "backlit", "Adjustable lighting helps in dim rooms."),
            pick("layout", ("full-size", "tenkeyless", "compact"), "{V}", "{v}"),
        ),
        colors("black", "white", "gray"), (19, 199),
        ("Spill-resistant design.", "Low-profile keys reduce finger travel.",
         "Switches between three paired devices."),
        ("for long writing sessions", "for coding and gaming"),
    ),
    SubcategorySpec(
        "webcams", "computer accessories", "Webcam", (),
        (
            pick("resolution", ("720p", "1080p", "4K"), "{v}", "{v}",
                 "Records video in {v} resolution."),
            flag("autofocus", "Autofocus", "autofocus",
                 "Autofocus keeps your face sharp as you move."),
            flag("microphone", None, "with microphone",
                 "Dual built-in microphones pick up your voice clearly."),
        ),
        colors("black", "white"), (25, 199),
        ("Clips onto any monitor or laptop lid.", "A privacy shutter slides over the lens.",
         "Light correction brightens dim rooms."),
        ("for video calls", "for streaming and online classes"),
    ),
    SubcategorySpec(
        "usb hubs", "computer accessories", "USB Hub",
        ("port adapter",),
        (
            pick("ports", (4, 7, 10), "{v}-Port", "{v} port"),
            flag("usb_c", "USB-C", "usb-c"),
            flag("hdmi", "HDMI", "hdmi", "An HDMI output drives an external screen."),
        ),
        colors("gray", "silver", "black"), (15, 89),
        ("Aluminum shell dissipates heat.", "Transfers files at up to 5 Gbps.",
         "Pass-through charging keeps your laptop powered."),
        ("for thin laptops with few ports", "for a tidy desk setup"),
    ),
    SubcategorySpec(
        "laptop stands", "computer accessories", "Laptop Stand",
        ("laptop riser", "laptop holder"),
        (
            flag("adjustable", "Adjustable", "adjustable",
                 "Height adjusts in six steps to raise the screen toward eye level."),
            pick("material", ("aluminum", "wood", "steel"), "{V}", "{v}"),
            flag("foldable", "Foldable", "foldable", "Folds flat for travel."),
        ),
        colors("silver", "black", "gray"), (19, 79),
        ("Open design lets air cool the machine.", "Silicone pads protect the finish.",
         "Improves posture by lifting the display."),
        ("for home offices", "for working from cafes"),
    ),
    # ------------------------------------------------------------------ home & kitchen
    SubcategorySpec(
        "coffee makers", "home & kitchen", "Coffee Maker",
        ("brewer",),
        (
            pick("cups", (4, 8, 12), "{v}-Cup", "{v} cup"),
            flag("programmable", "Programmable", "programmable",
                 "Set a timer at night and wake up to a fresh pot."),
            flag("grinder", "with Grinder", "with grinder",
                 "A built-in burr grinder grinds beans right before brewing."),
        ),
        colors("black", "stainless steel", "white", "red"), (29, 249),
        ("The warming plate keeps the carafe at serving temperature.",
         "A reusable filter cuts paper waste.", "Brews a full carafe in under ten minutes."),
        ("for busy mornings", "for the office kitchen"),
    ),
    SubcategorySpec(
        "kettles", "home & kitchen", "Electric Kettle",
        ("tea kettle",),
        (
            pick("capacity_l", (1.0, 1.5, 1.7), "{v}L", "{v} liter"),
            flag("temperature_control", "Variable Temperature", "temperature control",
                 "Preset temperatures suit green tea, oolong and pour-over coffee."),
            pick("material", ("glass", "stainless steel", "plastic"), "{V}", "{v}"),
        ),
        colors("black", "white", "silver"), (19, 119),
        ("Boils a full pot in about four minutes.", "Shuts off automatically when done.",
         "Cordless base spins 360 degrees."),
        ("for tea lovers", "for instant noodles and oatmeal"),
    ),
    SubcategorySpec(
        "travel mugs", "home & kitchen", "Travel Mug",
        ("tumbler", "commuter cup"),
        (
            pick("capacity_oz", (12, 16, 20, 24), "{v} oz", "{v} oz"),
            flag("insulated", "Insulated", "insulated",
                 "Double-wall vacuum walls hold heat through a long morning commute."),
            flag("leakproof", "Leakproof", "leakproof",
                 "A locking lid survives a tumble in a bag."),
        ),
        colors("black", "white", "teal", "red"), (12, 45),
        ("Fits most car cup holders.", "Dishwasher-safe lid.",
         "Comfortable to hold with one hand."),
        ("for commuters", "for road trips"),
    ),
    SubcategorySpec(
        "blenders", "home & kitchen", "Blender", ("personal blender",),
        (
            pick("watts", (300, 600, 1000, 1500), "{v}W", "{v} watt",
                 "A {v}-watt motor crushes ice and frozen fruit."),
            flag("portable", "Portable", "portable", "Recharges by USB and blends anywhere."),
            pick("jar_material", ("glass", "plastic"), None, "{v} jar"),
        ),
        colors("black", "white", "silver"), (25, 299),
        ("Stainless blades are easy to rinse.", "Pulse mode gives chunky salsa control.",
         "Blend-and-go cup doubles as a bottle."),
        ("for smoothies and shakes", "for soups and sauces"),
    ),
    SubcategorySpec(
        "air fryers", "home & kitchen", "Air Fryer",
        ("countertop cooker",),
        (
            pick("capacity_qt", (2, 4, 6, 8), "{v}-Quart", "{v} quart"),
            flag("digital", "Digital", "digital", "A touchscreen offers eight presets."),
            flag("dual_basket", "Dual-Basket", "dual basket",
                 "Two baskets cook a main and a side at the same time."),
        ),
        colors("black", "white", "gray"), (49, 229),
        ("Crisps food with a fraction of the oil of deep frying.",
         "Nonstick basket wipes clean.", "Preheats in about three minutes."),
        ("for quick weeknight dinners", "for crispy snacks"),
    ),
    # ------------------------------------------------------------------ furniture
    SubcategorySpec(
        "sofas", "furniture", "Sofa", ("settee",),
        (
            pick("seats", (2, 3, 4), "{v}-Seater", "{v} seater"),
            pick("material", ("velvet", "linen", "leather", "microfiber"), "{V}", "{v}"),
            flag("sleeper", "Sleeper", "sleeper",
                 "Pulls out into a bed for overnight guests."),
        ),
        colors("gray", "navy", "beige", "green", "brown"), (399, 2499),
        ("Deep cushions invite long movie nights.", "Removable covers can be washed.",
         "Kiln-dried hardwood frame resists sagging."),
        ("for living rooms", "for apartments and lounges"),
    ),
    SubcategorySpec(
        "office chairs", "furniture", "Office Chair", ("task chair",),
        (
            flag("ergonomic", "Ergonomic", "ergonomic",
                 "Contoured support follows the curve of the spine."),
            flag("lumbar_support", None, "lumbar support",
                 "An adjustable lumbar pad eases lower-back strain."),
            pick("material", ("mesh", "leather", "fabric"), "{V}", "{v}"),
        ),
        colors("black", "gray", "white"), (89, 899),
        ("Height and tilt adjust with one lever.", "Smooth casters roll on carpet and wood.",
         "Breathable back stays cool."),
        ("for long workdays", "for home offices"),
    ),
    SubcategorySpec(
        "desks", "furniture", "Desk", ("writing table", "computer table"),
        (
            flag("standing", "Standing", "standing",
                 "A quiet motor raises it to standing height at the press of a button."),
            pick("width_in", (40, 48, 55, 60), None, "{v} inch"),
            pick("material", ("oak", "walnut", "pine", "steel"), "{V}", "{v}"),
        ),
        colors("black", "white", "natural"), (119, 999),
        ("Cable tray hides cords.", "Scratch-resistant top.",
         "Wide surface fits two monitors."),
        ("for home offices", "for study rooms"),
    ),
    SubcategorySpec(
        "bookshelves", "furniture", "Bookshelf", ("shelving unit",),
        (
            pick("shelves", (3, 4, 5, 6), "{v}-Shelf", "{v} shelf"),
            pick("material", ("oak", "pine", "metal", "walnut"), "{V}", "{v}"),
        ),
        colors("black", "white", "natural"), (49, 499),
        ("Each shelf holds up to 40 pounds.", "Anti-tip hardware included.",
         "Open back makes a room feel airy."),
        ("for living rooms and studies", "for displaying books and plants"),
    ),
    SubcategorySpec(
        "bed frames", "furniture", "Bed Frame", ("bed base",),
        (
            flag("storage", "with Storage", "with storage",
                 "Under-bed drawers hold linens and seasonal clothes."),
            pick("material", ("wood", "metal", "upholstered"), "{V}", "{v}"),
        ),
        sizes("twin", "full", "queen", "king"), (149, 1299),
        ("No box spring needed.", "Slats support memory-foam mattresses.",
         "Assembles in under an hour."),
        ("for bedrooms", "for guest rooms"),
    ),
    # ------------------------------------------------------------------ apparel
    SubcategorySpec(
        "jackets", "apparel", "Jacket", ("coat", "shell"),
        (
            pick("color", ("black", "navy", "red", "green", "gray"), "{V}", "{v}"),
            flag("waterproof", "Waterproof", "waterproof",
                 "Fully taped seams keep you dry in a downpour."),
            flag("insulated", "Insulated", "insulated",
                 "Synthetic fill traps warmth on cold days."),
            pick("activity", ("running", "hiking", "casual"), "{V}", "{v}"),
        ),
        sizes("XS", "S", "M", "L", "XL"), (49, 349),
        ("Zippered pockets keep keys secure.", "Packs into its own pocket.",
         "Reflective trim adds visibility at night."),
        ("for wet weather", "for outdoor adventures"),
    ),
    SubcategorySpec(
        "t-shirts", "apparel", "T-Shirt", ("crew neck top",),
        (
            pick("color", ("black", "white", "navy", "gray", "olive"), "{V}", "{v}"),
            pick("material", ("cotton", "organic cotton", "polyester", "merino"), "{V}", "{v}"),
            pick("fit", ("slim", "regular", "oversized"), None, "{v} fit"),
        ),
        sizes("XS", "S", "M", "L", "XL"), (12, 59),
        ("Pre-shrunk fabric keeps its shape.", "Tagless collar avoids itching.",
         "Soft hand feel improves with washing."),
        ("for everyday wear", "for layering"),
    ),
    SubcategorySpec(
        "hoodies", "apparel", "Hoodie", ("pullover", "hooded top"),
        (
            pick("color", ("black", "gray", "navy", "maroon"), "{V}", "{v}"),
            flag("zip", "Zip-Up", "zip up"),
            flag("fleece", "Fleece-Lined", "fleece lined",
                 "Brushed fleece lining keeps the chill away on cool evenings."),
        ),
        sizes("XS", "S", "M", "L", "XL"), (29, 99),
        ("Kangaroo pocket warms hands.", "Ribbed cuffs hold their shape.",
         "Drawstring hood adjusts for fit."),
        ("for lounging and errands", "for cool mornings"),
    ),
    SubcategorySpec(
        "jeans", "apparel", "Jeans", ("denim",),
        (
            pick("fit", ("skinny", "slim", "straight", "relaxed"), "{V}", "{v} fit"),
            flag("stretch", "Stretch", "stretch", "A touch of elastane moves with you."),
            pick("wash", ("light", "medium", "dark"), "{V} Wash", "{v} wash"),
        ),
        sizes("28", "30", "32", "34", "36"), (39, 149),
        ("Reinforced pockets resist wear.", "Classic five-pocket styling.",
         "Garment-washed for a lived-in feel."),
        ("for everyday wear", "for weekend outings"),
    ),
    SubcategorySpec(
        "socks", "apparel", "Socks", ("hosiery",),
        (
            pick("material", ("cotton", "merino wool", "bamboo"), "{V}", "{v}"),
            flag("cushioned", "Cushioned", "cushioned",
                 "A padded sole softens every step."),
            pick("pack", (3, 6), "{v}-Pack", "{v} pack"),
        ),
        sizes("S", "M", "L"), (9, 39),
        ("Arch support keeps them in place.", "Seamless toe prevents rubbing.",
         "Breathable knit wicks away sweat."),
        ("for running and hiking", "for everyday comfort"),
    ),
    # ------------------------------------------------------------------ sports
    SubcategorySpec(
        "running shoes", "sports", "Running Shoes", ("runners",),
        (
            pick("color", ("black", "white", "blue", "orange"), "{V}", "{v}"),
            pick("terrain", ("road", "trail"), "{V}", "{v}"),
            flag("waterproof", "Waterproof", "waterproof",
                 "A waterproof membrane keeps feet dry through puddles."),
            pick("cushioning", ("light", "balanced", "max"), None, "{v} cushioning",
                 "Offers {v} cushioning underfoot."),
        ),
        sizes("7", "8", "9", "10", "11", "12"), (59, 199),
        ("A grippy outsole bites into wet surfaces.", "Breathable mesh upper.",
         "A rocker sole rolls you into the next stride."),
        ("for daily miles", "for race day"),
    ),
    SubcategorySpec(
        "yoga mats", "sports", "Yoga Mat", ("workout mat",),
        (
            pick("thickness_mm", (4, 6, 8), "{v}mm", "{v}mm",
                 "Its {v}mm layer cushions knees and wrists."),
            flag("non_slip", "Non-Slip", "non slip",
                 "A textured surface holds steady even in sweaty sessions."),
            pick("material", ("tpe", "natural rubber", "pvc", "cork"), None, "{v}"),
        ),
        colors("purple", "blue", "black", "green"), (19, 129),
        ("Comes with a carry strap.", "Alignment lines help with posture.",
         "Rolls up tight for storage."),
        ("for yoga and stretching", "for home workouts"),
    ),
    SubcategorySpec(
        "water bottles", "sports", "Water Bottle", ("hydration bottle",),
        (
            pick("capacity_oz", (18, 24, 32, 40), "{v} oz", "{v} oz"),
            flag("insulated", "Insulated", "insulated",
                 "Vacuum insulation keeps water icy for a full day and coffee hot for hours."),
            flag("straw_lid", "with Straw Lid", "straw lid"),
        ),
        colors("black", "white", "teal", "orange"), (12, 55),
        ("BPA-free and dishwasher safe.", "A wide mouth fits ice cubes.",
         "Powder-coated finish resists sweating."),
        ("for the gym and hikes", "for staying hydrated at work"),
    ),
    SubcategorySpec(
        "dumbbells", "sports", "Dumbbells", (),
        (
            pick("weight_lb", (5, 10, 15, 25, 50), "{v} lb", "{v} lb"),
            flag("adjustable", "Adjustable", "adjustable",
                 "A dial changes the load in seconds."),
            pick("coating", ("neoprene", "rubber", "cast iron"), "{V}", "{v}"),
        ),
        colors("black", "blue", "purple", "gray"), (15, 399),
        ("Knurled handles improve grip.", "Hexagonal ends stop rolling.",
         "Quiet on hardwood floors."),
        ("for home gyms", "for strength training"),
    ),
    SubcategorySpec(
        "backpacks", "sports", "Backpack", ("daypack",),
        (
            pick("capacity_l", (20, 30, 45), "{v}L", "{v} liter"),
            flag("waterproof", "Waterproof", "waterproof",
                 "Coated fabric keeps gear dry in a storm."),
            flag("laptop_sleeve", None, "laptop sleeve",
                 "A padded sleeve fits up to a 16-inch notebook."),
        ),
        colors("black", "green", "gray", "orange"), (29, 199),
        ("Padded straps spread the load.", "Side pockets hold bottles.",
         "Ventilated back panel reduces sweat."),
        ("for hiking and travel", "for commuting"),
    ),
    # ------------------------------------------------------------------ beauty
    SubcategorySpec(
        "moisturizers", "beauty", "Moisturizer", ("hydrator",),
        (
            pick("skin_type", ("dry", "oily", "sensitive", "combination"), "for {V} Skin",
                 "for {v} skin"),
            pick("spf", (0, 15, 30), "SPF {v}", "spf {v}"),
            flag("fragrance_free", "Fragrance-Free", "fragrance free",
                 "No added fragrance, so it suits reactive skin."),
        ),
        sizes("50 ml", "100 ml"), (9, 69),
        ("Absorbs quickly without a greasy finish.", "Hyaluronic acid draws in moisture.",
         "Dermatologist tested."),
        ("for daily skincare", "for morning and night routines"),
    ),
    SubcategorySpec(
        "shampoos", "beauty", "Shampoo", ("hair cleanser",),
        (
            pick("hair_type", ("curly", "dry", "oily", "color-treated"), "for {V} Hair",
                 "for {v} hair"),
            flag("sulfate_free", "Sulfate-Free", "sulfate free",
                 "A gentle sulfate-free formula cleans without stripping."),
            pick("scent", ("unscented", "citrus", "lavender", "coconut"), None, "{v}"),
        ),
        sizes("250 ml", "500 ml", "1 l"), (6, 39),
        ("Rinses clean and leaves hair soft.", "Safe for daily use.",
         "Recyclable bottle."),
        ("for everyday washing", "for salon-quality results at home"),
    ),
    SubcategorySpec(
        "hair dryers", "beauty", "Hair Dryer", ("hairdryer", "blower"),
        (
            pick("watts", (1200, 1800, 2000), "{v}W", "{v} watt"),
            flag("ionic", "Ionic", "ionic",
                 "Ionic airflow tames frizz and adds shine."),
            flag("travel", "Travel", "travel", "A folding handle packs into a suitcase."),
        ),
        colors("black", "white", "pink"), (19, 299),
        ("Three heat and two speed settings.", "A cool-shot button locks in styles.",
         "Includes a concentrator nozzle."),
        ("for fast styling", "for everyday drying"),
    ),
    SubcategorySpec(
        "electric toothbrushes", "beauty", "Electric Toothbrush",
        ("power toothbrush",),
        (
            pick("modes", (2, 3, 5), "{v}-Mode", "{v} mode"),
            flag("pressure_sensor", None, "pressure sensor",
                 "A sensor warns you when you brush too hard."),
            flag("travel_case", "with Travel Case", "travel case"),
        ),
        colors("white", "black", "blue", "pink"), (24, 199),
        ("A two-minute timer pulses every 30 seconds.", "Battery lasts about three weeks.",
         "Removes more plaque than a manual brush."),
        ("for healthier gums", "for daily oral care"),
    ),
    SubcategorySpec(
        "sunscreens", "beauty", "Sunscreen", ("sun lotion", "sun cream"),
        (
            pick("spf", (30, 50, 70), "SPF {v}", "spf {v}"),
            flag("water_resistant", "Water-Resistant", "water resistant",
                 "Stays on for 80 minutes of swimming."),
            flag("mineral", "Mineral", "mineral",
                 "Zinc oxide shields skin without chemical filters."),
        ),
        sizes("50 ml", "100 ml", "200 ml"), (8, 39),
        ("Broad-spectrum UVA and UVB protection.", "Leaves no white cast.",
         "Reef-friendly formula."),
        ("for beach days", "for daily outdoor wear"),
    ),
)  # fmt: skip

# {a_quality} = quality word with "a"/"an" (or no article for plural nouns like "socks").
INTRO_TEMPLATES: tuple[str, ...] = (
    "The {brand} {model} is {a_quality} {noun} {use}.",
    "Meet the {model}, {a_quality} {noun} from {brand} {use}.",
    "{brand} built its {quality} {noun} {use}.",
    "{brand} designed the {model} {noun} {use}.",
)
QUALITY_WORDS: tuple[str, ...] = (
    "well-made", "dependable", "thoughtfully designed", "great-value", "premium", "everyday",
)  # fmt: skip
CLOSING_SENTENCES: tuple[str, ...] = (
    "Backed by a two-year warranty.",
    "Ships in plastic-free packaging.",
    "Reviewers praise its build quality.",
    "Free returns within 30 days.",
)

# Held-out query words (docs/DECISIONS.md D-013): synonym phrases reserved for golden queries.
# The generator never writes them into catalog text for that subcategory (not in titles, tags,
# attributes or descriptions), so a synonym query can only be answered semantically.
# A test checks every subcategory's products against its held-out key terms.
QUERY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "headphones": ("earphones",),
    "speakers": ("boombox",),
    "monitors": ("display",),
    "smartwatches": ("fitness watch",),
    "power banks": ("battery pack",),
    "mice": ("pointing device",),
    "keyboards": ("keypad",),
    "webcams": ("web camera",),
    "usb hubs": ("dongle", "docking station"),
    "laptop stands": ("notebook stand",),
    "coffee makers": ("coffee machine",),
    "kettles": ("water boiler",),
    "travel mugs": ("thermos",),
    "blenders": ("smoothie maker",),
    "air fryers": ("convection oven",),
    "sofas": ("couch",),
    "office chairs": ("desk chair",),
    "desks": ("workstation",),
    "bookshelves": ("bookcase",),
    "bed frames": ("platform bed",),
    "jackets": ("windbreaker", "anorak"),
    "t-shirts": ("tee",),
    "hoodies": ("sweatshirt",),
    "jeans": ("trousers",),
    "socks": ("crew socks",),
    "running shoes": ("sneakers", "trainers", "jogging shoes"),
    "yoga mats": ("exercise mat", "pilates mat"),
    "water bottles": ("flask", "canteen"),
    "dumbbells": ("hand weights",),  # not "free weights": "Free returns..." closing sentence
    "backpacks": ("rucksack", "knapsack"),
    "moisturizers": ("face cream", "lotion"),
    "shampoos": (),
    "hair dryers": ("blow dryer",),
    "electric toothbrushes": ("sonic toothbrush",),
    "sunscreens": ("sunblock",),
}

SUBCATEGORY_BY_KEY: dict[str, SubcategorySpec] = {s.key: s for s in SUBCATEGORIES}
BRAND_BY_NAME: dict[str, Brand] = {b.name: b for b in BRANDS}
