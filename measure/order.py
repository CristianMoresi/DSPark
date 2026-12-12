# Compares the listings of builds of the measurement program (MSVC /FA .asm,
# GCC or Clang -S), their labels made anonymous.
#   order.py order <a> <b> [<c> ...] > order.txt
#     A link order (MSVC /ORDER:@file, Clang on macOS -order_file): first
#     every function each build has with the same body, by name, then those
#     whose bodies differ, then the rest. A row that runs only code every
#     build shares then has the same layout in each, and the builds compare
#     their code alone.
#   order.py same <a> <b>
#     How many functions the two have alike, and which differ.
import re
import sys

MSVC_LABEL = re.compile(r'\$\w+@\w+')
MSVC_NAMED = re.compile(r'(\?\?_C@\S+|\btv\d+|\$T\d+)')
LOCAL = re.compile(r'^(\.L|L(BB|tmp|CPI|func_begin|func_end|loh|JTI|_)|l_|lCPI|ltmp)')
ANON = re.compile(r'(\.L[A-Za-z]*\d+|\b[Ll](BB|tmp|CPI|loh|JTI)\d+(_\d+)?|\bltmp\d+)')


def msvc_functions(path):
    out = {}
    name = None
    body = []
    for line in open(path, encoding='utf-8', errors='replace'):
        line = line.rstrip('\n')
        m = re.match(r'^(\S+)\s+PROC\b', line)
        if m:
            name = m.group(1)
            body = []
            continue
        if name is None:
            continue
        if re.match(r'^\S+\s+ENDP\b', line):
            out[name] = body
            name = None
            continue
        s = line.split(';', 1)[0].strip()
        if s and not s.startswith('npad'):
            body.append(re.sub(r'\s+', ' ', MSVC_NAMED.sub('N', MSVC_LABEL.sub('L', s))))
    return out


def gnu_functions(path):
    out = {}
    name = None
    body = []
    for line in open(path, encoding='utf-8', errors='replace'):
        line = line.rstrip('\n')
        m = re.match(r'^([A-Za-z_.$][\w.$]*):', line)
        if m and not LOCAL.match(m.group(1)):
            name = m.group(1)
            body = []
            continue
        if name is None:
            continue
        s = line.strip()
        if s == '.cfi_endproc' or line.startswith('\t.size\t' + name + ','):
            out[name] = body
            name = None
            continue
        if not s or s.startswith('.cfi') or s.startswith('.p2align') or s.startswith('.loc') or s.startswith('#') \
                or s.startswith(';') or s.startswith('//'):
            continue
        body.append(ANON.sub('L', s.split(';')[0].rstrip()))
    return out


def parse(path):
    return (msvc_functions if path.endswith('.asm') else gnu_functions)(path)


if len(sys.argv) < 4 or sys.argv[1] not in ('order', 'same'):
    sys.exit('order.py order|same <listing> <listing> ...')
if sys.argv[1] == 'same':
    a, b = parse(sys.argv[2]), parse(sys.argv[3])
    common = set(a) & set(b)
    differ = sorted(n for n in common if a[n] != b[n])
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    print('SAME %s %s: %d functions alike, %d differ, %d in the first only, %d in the second only'
          % (sys.argv[2], sys.argv[3], len(common) - len(differ), len(differ), len(only_a), len(only_b)))
    for n in differ:
        print('SAME   differs %s (%d and %d lines)' % (n[:140], len(a[n]), len(b[n])))
    for n in only_a:
        print('SAME   first only %s (%d lines)' % (n[:140], len(a[n])))
    for n in only_b:
        print('SAME   second only %s (%d lines)' % (n[:140], len(b[n])))
    sys.exit(0)
builds = [parse(p) for p in sys.argv[2:]]
common = set(builds[0])
for b in builds[1:]:
    common &= set(b)
same = sorted(n for n in common if all(b[n] == builds[0][n] for b in builds[1:]))
differ = sorted(common - set(same))
rest = sorted(set().union(*builds) - common)
print(chr(10).join(same + differ + rest))
sys.stderr.write('order: %d alike, %d differ, %d in some builds only' % (len(same), len(differ), len(rest)) + chr(10))
