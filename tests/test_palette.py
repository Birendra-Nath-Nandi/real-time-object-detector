"""Colours must be stable, per class, and readable."""

from src.palette import COCO_NAMES, class_palette, colour_for, text_colour_for


def test_every_coco_class_gets_a_colour():
    palette = class_palette(tuple(COCO_NAMES))
    assert len(palette) == len(COCO_NAMES)
    assert all(isinstance(c, tuple) and len(c) == 3 for c in palette.values())


def test_colour_is_stable_for_the_same_class():
    assert colour_for("person") == colour_for("person")
    assert colour_for("person") != colour_for("cup")


def test_unknown_class_still_gets_a_visible_colour():
    # Simulated classes and fine-tuned models have names COCO never contained.
    colour = colour_for("sprite")
    assert isinstance(colour, tuple) and len(colour) == 3
    # Not near-grey: a silent grey default would look like a drawing bug.
    assert max(colour) - min(colour) > 40


def test_palette_is_cached_but_returns_equal_values():
    names = ("person", "cup")
    assert class_palette(names) == class_palette(names)
    assert class_palette(names) == {name: colour_for(name) for name in names}


def test_ink_contrasts_with_fill():
    assert text_colour_for((0, 0, 0)) == (255, 255, 255)      # white ink on dark
    assert text_colour_for((230, 230, 230)) == (20, 20, 20)    # near-black on light


def test_ink_is_readable_on_every_class_colour():
    def luma(bgr):
        b, g, r = bgr
        return 0.114 * b + 0.587 * g + 0.299 * r

    palette = class_palette(tuple(COCO_NAMES))
    for name, colour in palette.items():
        ink = text_colour_for(colour)
        assert abs(luma(colour) - luma(ink)) > 80, f"{name}: {colour} vs {ink}"
