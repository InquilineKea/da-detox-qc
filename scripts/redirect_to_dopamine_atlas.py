#!/usr/bin/env python3
"""Preserve all original database, calculation files, and HTML; redirect old public notebook URLs."""
from pathlib import Path
import re
from html import escape
ROOT=Path(__file__).resolve().parents[1]
OLD='https://inquilinekea.github.io/da-detox-qc/'
NEW='https://inquilinekea.github.io/dopamine-quinone-detox-atlas/'
MARK='<!-- DOPAMINE-ATLAS-MOVED-V1 -->'
SCRIPT=MARK+"""<script>(function(){var old='/da-detox-qc/',path=location.pathname;if(location.hostname.toLowerCase()==='inquilinekea.github.io'){if(path===old.slice(0,-1))path=old;if(path.indexOf(old)===0){location.replace('https://inquilinekea.github.io/dopamine-quinone-detox-atlas/'+path.slice(old.length)+location.search+location.hash);}}})();</script>"""
for f in ['index.html','notebook/da-detox-notebook.html']:
    p=ROOT/f
    src=p.read_text(encoding='utf-8')
    if MARK in src: continue
    target=NEW+('' if f=='index.html' else f)
    t=src.replace(OLD,NEW)
    t,n=re.subn(r'<head\b[^>]*>',lambda m:m.group(0)+SCRIPT,t,count=1,flags=re.I)
    assert n==1,f
    banner='<noscript><p>The public notebook moved to <a href="'+escape(target,quote=True)+'">Dopamine Quinone Detoxification Atlas</a>. The original scientific content remains below.</p></noscript>'
    t,n=re.subn(r'<body\b[^>]*>',lambda m:m.group(0)+banner,t,count=1,flags=re.I)
    assert n==1,f
    p.write_text(t,encoding='utf-8')
for f in ['index.html','notebook/da-detox-notebook.html']:
    assert MARK in (ROOT/f).read_text(encoding='utf-8')
print('Preserved legacy root and notebook links, including their query and fragment state.')
