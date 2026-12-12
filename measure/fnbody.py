# One function's body out of a compiler listing (see fndiff.py): its size,
# its calls and its lines (at most a given number), each prefixed FB.
#   python fnbody.py <listing> <part of the symbol> [max lines]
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
        out.append(re.sub(r'\s+', ' ', t))
    return name, out


def calls(lines):
    found = []
    for l in lines:
        p = l.split()
        if len(p) > 1 and p[0] in ('call', 'jmp', 'bl', 'b', 'callq', 'jmpq') and not p[1].startswith(('L', 'SHORT', '.L')):
            found.append(' '.join(p[1:])[:110])
    return found



if __name__ == '__main__':
    args = sys.argv[1:]
    limit = int(args[2]) if len(args) > 2 else 300
    name, lines = body(args[0], args[1])
    c = calls(lines)
    print('FN %s: %d lines, %d calls %s' % (name[:100], len(lines), len(c), '; '.join(sorted(set(c)))[:400]))
    for i, l in enumerate(lines[:limit]):
        print('FB %4d %s' % (i, l))
    if len(lines) > limit:
        print('FB ...')
