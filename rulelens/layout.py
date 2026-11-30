


FREE = True


def _one(job):
    from .layout_boxes import load, parse, parse_partitions
    ds, qid, img, opt_text = job
    try:
        lay = parse(load(img, scale_to=1000))
    except Exception as e:
        return dict(id=qid, kind='error', err=str(e)[:100], 版面完整=False)
    rec = dict(id=qid, kind=lay['kind'], qpos=lay['qpos'], size=list(lay['size']),
               stem=[dict(box=[int(v) for v in s['box']], q=s['q'], grp=s['grp'], row=s['row'], col=s['col']) for s in lay['stem']],
               options={k: [int(v) for v in b] for k, b in lay['options'].items()},
               items=[[int(v) for v in b] for b in lay['items']], partitions=None)
    if lay['kind'] == 'group':
        parts = parse_partitions(opt_text)
        n = len(lay['items'])
        ok = len(parts) == 4 and all(len(g1) + len(g2) == n for g1, g2 in parts.values())
        rec['partitions'] = {k: [list(g1), list(g2)] for k, (g1, g2) in parts.items()} if ok else None
    if lay['kind'] in ('seq', 'grid9', 'inline') and lay['qpos'] is None and len(lay['options']) == 4:
        rec['kind'] = 'same'
    rec['版面完整'] = (rec['kind'] in ('seq', 'grid9', 'inline', 'same') and len(lay['options']) == 4) or \
                   (rec['kind'] == 'group' and rec['partitions'] is not None)
    if not rec['版面完整'] and FREE:
        # 兜底切分：原切分找不到方框或不完整时，按空白切；只在原切分失败时用，不影响已能切的题
        from .layout_free import parse_any, complete
        lay2 = parse_any(load(img, scale_to=1000))
        if complete(lay2):
            rec2 = dict(id=qid, kind=lay2['kind'], qpos=lay2['qpos'], size=list(lay2['size']),
                        stem=[dict(box=[int(v) for v in s['box']], q=s['q'], grp=s['grp'], row=s['row'], col=s['col']) for s in lay2['stem']],
                        options={k: [int(v) for v in b] for k, b in lay2['options'].items()},
                        items=[[int(v) for v in b] for b in lay2['items']], partitions=None, 兜底切分=lay2.get('free'))
            if lay2['kind'] == 'group':
                parts = parse_partitions(opt_text)
                ok = len(parts) == 4 and all(len(g1) + len(g2) == 6 for g1, g2 in parts.values())
                rec2['partitions'] = {k: [list(g1), list(g2)] for k, (g1, g2) in parts.items()} if ok else None
            rec2['版面完整'] = lay2['kind'] != 'group' or rec2['partitions'] is not None
            if rec2['版面完整']:
                return rec2
    return rec
