# Counts, in one function of each listing, the moves of a constant that
# does not fit in 32 bits (movabs on GCC and Clang; MSVC writes them in
# decimal or as hexadecimal with an H), the single-bit operations (bt, btr,
# bts, btc) and the shifts, with the total of instructions: whether a form
# of the arithmetic on the grid units leaves 64-bit constants in the
# per-sample loops.
#   python imm.py <function> <listing> [<listing> ...]
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fnbody import body  # noqa: E402

NUM = re.compile(r'^[$]?(-?[0-9]+|0?[0-9a-fA-F]+[hH])$')


def big(line):
    p = line.replace(',', ' ').split()
    if len(p) < 3 or not p[0].startswith('mov'):
        return False
    for operand in (p[1], p[-1]):
        m = NUM.match(operand)
        if m:
            s = m.group(1)
            v = int(s[:-1], 16) if s[-1] in 'hH' else int(s)
            if abs(v) >= 2 ** 31:
                return True
    return False


def count(lines):
    wide = sum(1 for l in lines if big(l))
    bits = sum(1 for l in lines if l.split()[0].rstrip('qlw') in ('bt', 'btr', 'bts', 'btc'))
    shifts = sum(1 for l in lines if l.split()[0].rstrip('qlw') in ('shr', 'shl', 'sar', 'lsr', 'lsl', 'asr'))
    return wide, bits, shifts


if __name__ == '__main__':
    fn = sys.argv[1]
    for path in sys.argv[2:]:
        name, lines = body(path, fn)
        if not lines:
            print('IMM %-28s %s: not found' % (os.path.basename(path), fn))
            continue
        wide, bits, shifts = count(lines)
        print('IMM %-28s %-22s %5d lines, imm64 %3d, bit ops %3d, shifts %3d'
              % (os.path.basename(path), fn, len(lines), wide, bits, shifts))
