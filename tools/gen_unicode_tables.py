#!/usr/bin/env python3
import sys
import unicodedata

UPPER = 1
LOWER = 2
MODLO = 4
MARK = 8
NUM = 16
SPACE = 32

WHITE_SPACE = [(0x09, 0x0D), (0x20, 0x20), (0x85, 0x85), (0xA0, 0xA0), (0x1680, 0x1680),
               (0x2000, 0x200A), (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F),
               (0x3000, 0x3000)]

def flags(cp):
    cat = unicodedata.category(chr(cp))
    f = {"Lu": UPPER, "Lt": UPPER, "Ll": LOWER, "Lm": MODLO, "Lo": MODLO,
         "Mn": MARK, "Mc": MARK, "Me": MARK, "Nd": NUM, "Nl": NUM, "No": NUM}.get(cat, 0)
    if any(a <= cp <= b for a, b in WHITE_SPACE):
        f |= SPACE
    return f

def main():
    ranges = []
    for cp in range(0x110000):
        f = flags(cp)
        if f == 0:
            continue
        if ranges and ranges[-1][1] == cp - 1 and ranges[-1][2] == f:
            ranges[-1][1] = cp
        else:
            ranges.append([cp, cp, f])
    out = sys.stdout
    out.write("#![allow(dead_code)]\n\n")
    out.write(f"pub const UNICODE_VERSION: &str = \"{unicodedata.unidata_version}\";\n\n")
    for name, v in [("UPPER", UPPER), ("LOWER", LOWER), ("MODLO", MODLO), ("MARK", MARK),
                    ("NUM", NUM), ("SPACE", SPACE)]:
        out.write(f"pub const {name}: u8 = {v};\n")
    out.write("\n")
    out.write(f"pub static RANGES: [(u32, u32, u8); {len(ranges)}] = [\n")
    for a, b, f in ranges:
        out.write(f"    (0x{a:X}, 0x{b:X}, {f}),\n")
    out.write("];\n\n")
    out.write('''#[inline]
pub fn flags(c: char) -> u8 {
    let cp = c as u32;
    match RANGES.binary_search_by(|&(a, b, _)| {
        if b < cp {
            std::cmp::Ordering::Less
        } else if a > cp {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    }) {
        Ok(i) => RANGES[i].2,
        Err(_) => 0,
    }
}
''')

if __name__ == "__main__":
    main()
