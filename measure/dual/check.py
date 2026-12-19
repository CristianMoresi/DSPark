"""Verify every row and show the effect of the input interface."""
import math
import sys
from pathlib import Path

sets = sys.argv[1].split()
rounds = int(sys.argv[2])
objects = {}
calls = {}
sizes = set()
data = {}
paths = {}
widths = {}
accuracy = {}
errors = 0
for name in sys.argv[3:]:
    seen = set()
    count_path = 0
    tag = None
    count = 0
    for line in Path(name).read_text().splitlines():
        p = line.split()
        if p[0] == "OBJECT":
            assert tag is None
            tag = p[1]
            objects.setdefault(tag,set()).add(tuple(map(int,p[2:])))
            assert tag in sets
        if p[0] == "PATH":
            count_path += 1
            key = tuple(map(int,p[1:4]))
            path = (int(p[4]),int(p[5]),int(p[6]),float(p[7]),int(p[8]),float(p[9]))
            assert paths.setdefault(key,path) == path
        if p[0] == "DONE":
            print(line)
            assert p[1] == tag
            calls[tag] = calls.get(tag,0) + 1
            errors += int(p[2])
        if p[0] == "BYTES":
            sizes.add(tuple(map(int,p[1:])))
        if p[0] == "PWQ":
            assert len(p) == 8 and p[1] == tag
            key = (int(p[2]), int(p[3]), p[4])
            value = (int(p[5]),int(p[6]),float(p[7]))
            assert math.isfinite(value[-1])
            assert accuracy.setdefault(tag,{}).setdefault(key,value) == value
        if p[0] == "PW":
            assert len(p) == 10 and p[1] == tag
            key = (int(p[2]), int(p[3]), p[4])
            value = (float(p[5]), p[6])
            original = tag == "ref" and p[4].startswith("Z")
            flagged = original and (p[4] == "Zstopped" or (p[4] == "Zoriginal" and int(p[2]) < 3))
            assert math.isfinite(value[0]) and value[0] > 0 and not any(map(int,p[7:9]))
            assert int(p[9]) == (2 if flagged else 0), (tag,key,p[9])
            assert key not in seen
            seen.add(key)
            table = widths.setdefault(tag,{})
            if key in table:
                assert value[1] == table[key][1], (tag,key)
                value = min(value,table[key])
            table[key] = value
        if p[0] != "TR":
            continue
        count += 1
        assert len(p) == 14
        key = tuple(map(int,p[2:6])) + (p[6],)
        entry = (float(p[7]),p[8],*map(int,p[9:13]),float(p[13]))
        if not (math.isfinite(entry[0]) and entry[0] > 0) or any(entry[2:]):
            if errors < 16:
                print("difference",line)
            errors += 1
        assert p[1] == tag and key not in seen
        seen.add(key)
        current = data.setdefault(p[1],{})
        if key in current:
            assert entry[1:] == current[key][1:], (key,p[1])
            entry = min(entry, current[key])
        current[key] = entry
    print("READ",name,count)
    assert count == (8092 if tag == 'ref' else 3060)
    assert len(seen) == count + (492 if tag == 'ref' else 132)
    assert count_path == (204 if tag == 'ref' else 0)
assert len(sizes) == 1
print("BYTES",*next(iter(sizes)))
assert set(data) == set(sets)
for tag in sets:
    print("OBJECT",tag,calls[tag],objects[tag])
    assert calls[tag] == rounds and objects[tag] == objects['main'] and len(objects[tag]) == 1
assert len(paths) == 204
print("requests",len(paths),"unrepresentable",sum(v[1] for v in paths.values()))
assert all(not v[1] for v in paths.values())
for way in range(3):
    for n in (16,64,512,1):
        a = [v for k,v in paths.items() if k[1:] == (way,n) and not v[0]]
        print("requests",way,n,len(a),sum(v[2] for v in a),max(v[3] for v in a),
              sum(v[4] for v in a),max(v[5] for v in a))
a = data["main"]
assert len(a) == 3060
for name in sets:
    alt = data[name]
    missing = [k for k in a if k not in alt or a[k][1] != alt[k][1]]
    print("samples",name,len(alt),len(missing),missing[:4])
    errors += len(missing)
ref = data["ref"]
for family in ("Aone","Alocal","Aheld","Areset","Asettled","Amod","Apos","Aramp","B","C","Csquare"):
    chosen = [k for k in ref if k[-1] == family]
    print("interface",family,len(chosen))
    assert len(chosen) == {"Aone":816,"Alocal":816,"Amod":544,"Apos":544,"B":408,"C":612,"Csquare":204}.get(family,272)
for name,rows in data.items():
    wrong = []
    for key,v in rows.items():
        w,p,way,b,k = key
        if way == 2 or b == 1 or k == 'Areset':
            continue
        if v[1] != rows[w,p,way,1,k][1]:
            wrong.append(key)
    for (w,p,way,b,k),v in rows.items():
        if k.endswith(('Ramp','Block')) and v[1] != rows[w,p,way,b,k[:-4] if k.endswith('Ramp') else k[:-5]][1]:
            wrong.append((w,p,way,b,k))
    print("partitions",name,len(wrong),wrong[:4])
    errors += len(wrong)
resets = [(k,v) for k,v in ref.items() if k[-1] == "Areset"]
print("reset hashes changed",sum(v[1] != ref[k[:-1]+("Asettled",)][1] for k,v in resets),"of",len(resets))
with open('best.txt','w') as stream:
    for key,path in paths.items():
        print('P',*key,*path,file=stream)
    for name in sets:
        for key,(t,h,*_) in sorted(data[name].items()):
            print('R',name,*key,t,h,file=stream)
fourth = widths["ref"]
quality = accuracy["ref"]
keys = [k for k in fourth if k[-1].startswith("F")]
assert len(keys) == 132
assert len([k for k in fourth if k[-1].startswith("Z")]) == 132
with open("builds.txt","w") as stream:
    for key in sorted(keys):
        row,block,kind = key
        raw = row,block,"Z"+kind[1:]
        t,h = fourth[key]
        u,g = fourth.pop(raw)
        assert h == g and quality[key] == quality.pop(raw)
        print(row,block,kind,t,u,h,file=stream)
        fourth[key] = (min(t,u),h)
print("Dual check",len(keys),"matched")
with open("fourth.txt","w") as stream:
    for key in sorted(keys):
        row,block,kind = key
        t,h = fourth[key]
        bad,pos,peak = quality[key]
        assert h == fourth[row,1,kind][1] and (bad,pos,peak) == quality[row,1,kind]
        print("F",row,block,kind[1:],t,h,bad,pos,peak,file=stream)
for key in keys:
    del fourth[key]
    del quality[key]
print("Independent pulses",len(keys))
guarded = {"main","mainc","prev","ref"}
with open("accuracy.txt","w") as stream:
    for label in sets:
        table = accuracy[label]
        assert len(table) == 132
        worst = flagged = differing = 0
        for key,(bad,pos,peak) in sorted(table.items()):
            row,block,kind = key
            assert table[row,1,kind] == (bad,pos,peak)
            fixed = kind in ('shared','tick','stopped') or (kind=='original' and row in (0,1,2,5)) or (kind=='corner' and row==5)
            if label in guarded:
                assert table[key] == accuracy['main'][key]
            else:
                assert bad == 0 and peak <= 1.e-14, (label,key,bad,pos,peak)
            same = widths[label][key][1] == widths['main'][key][1]
            if fixed or label in guarded:
                assert same, (label,key)
            flagged += bad
            worst = max(worst,peak)
            differing += not same
            print('ERR',label,*key,bad,pos,peak,int(same),file=stream)
        print("Precision",label,len(table),flagged,differing,worst)
        if label in guarded:
            assert worst > 1.99
with open('pulse.txt','w') as stream:
    for label in sets:
        table = widths[label]
        assert len(table) == (228 if label == 'ref' else 132)
        for key,(t,h) in table.items():
            row,block,kind = key
            assert h == table[row,1,kind][1], (label,key,h,table[row,1,kind])
            if kind in ('shared','tick','stopped'):
                assert h == widths['main'][key][1], (label,key)
            if kind in ('Apos','Amod'):
                assert h == table[row,block,'Aone'][1], (key,h,table[row,block,'Aone'])
            print('W',label,*key,t,h,file=stream)
        print("Width",label,len(table))
assert accuracy["prior"] == accuracy["combined"]
assert set(widths["prior"]) == set(widths["combined"])
assert all(widths["prior"][k][1] == widths["combined"][k][1] for k in widths["prior"])
print("Production matches the selected pulse form", len(widths["prior"]))
assert all(data["prior"][k][1:] == data["combined"][k][1:] for k in data["prior"])
print("Production matches the selected sample paths", len(data["prior"]))
print("Status",errors)
sys.exit(int(errors != 0))
