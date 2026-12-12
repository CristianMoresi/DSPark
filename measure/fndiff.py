# One function's body in two compiler listings (GCC or Clang, ELF or
# Mach-O, and MSVC /FA), the labels and constant names made anonymous: its
# size and calls in each, then a unified diff of the two (at most a given
# number of lines).
#   python fndiff.py <a listing> <b listing> <part of the symbol> [max lines]
import difflib
import re
import sys

LABEL = re.compile(r'(\.L[A-Za-z_]*\d+(_\d+)?|LBB\d+_\d+|lCPI\d+_\d+|Ltmp\d+|Lloh\d+|LJTI\d+_\d+'
                   r'|\$LN\d+@[\w?@$]+|__real@[0-9a-fA-F]+|__xmm@[0-9a-fA-F]+|__ymm@[0-9a-fA-F]+)')


def body(path, part):
    lines = open(path, encoding='utf-8', errors='replace').read().split('\n')
    msvc = any(' PROC' in l for l in lines)
    macho = any('__TEXT' in l for l in lines[:400])
    out, on, name = [], False, ''
    for raw in lines:
        t = raw.replace('\t', ' ').strip()
        if msvc or macho:
            t = t.split(';')[0].strip()
        if '//' in t:
            t = t.split('//')[0].strip()
        if not on:
            if msvc:
                if ' PROC' in t and part in t.split(' PROC')[0]:
                    on, name = True, t.split(' PROC')[0]
            else:
                m = re.match(r'^([_A-Za-z][\w.$]*):', t)
                if m and part in m.group(1):
                    on, name = True, m.group(1)
            continue
        if (msvc and ' ENDP' in t) or (not msvc and (t.startswith('.cfi_endproc') or t.startswith('.size'))):
            break
        if not t or t.startswith('#') or (t.startswith('.') and not t.endswith(':')):
            continue
        out.append(re.sub(r'\s+', ' ', LABEL.sub('L', t)))
    return name, out


def calls(lines):
    found = []
    for l in lines:
        p = l.split()
        if len(p) > 1 and p[0] in ('call', 'jmp', 'bl', 'b', 'callq', 'jmpq') and not p[1].startswith(('L', 'SHORT', '.L')):
            found.append(' '.join(p[1:])[:110])
    return found


args = sys.argv[1:]
limit = int(args[3]) if len(args) > 3 else 200
na, a = body(args[0], args[2])
nb, b = body(args[1], args[2])
for tag, n, x in (('a', na, a), ('b', nb, b)):
    c = calls(x)
    print('FN %s %s: %d lines, %d calls %s' % (tag, n[:100], len(x), len(c), '; '.join(sorted(set(c)))[:400]))
if not a or not b:
    sys.exit(0)
if a == b:
    print('FN same instructions')
    sys.exit(0)
count = 0
for l in difflib.unified_diff(a, b, 'a', 'b', n=2, lineterm=''):
    print('FD ' + l)
    count += 1
    if count >= limit:
        print('FD ...')
        break
