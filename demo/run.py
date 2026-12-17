"""Offline lexical control and optional Ollama walkthrough. Python 3.9+."""
import argparse
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEWS = ROOT / 'demo/news'
QUESTIONS = [
    ('How many 5G users does India aim to reach by 2030?', 'india-5g'),
    ('Which power connectors does the RTX 5090 mod use?', 'rtx-5090'),
    ('How much did Atelier lend for Griffin House?', 'griffin-house'),
]

def terms(s):
    return re.findall(r'[a-z0-9]+', s.lower())

def offline(folder, exe, question):
    docs = {p.stem: p.read_text(encoding='utf8').strip() for p in sorted(NEWS.glob('*.txt'))}
    vocab = sorted(set(terms(' '.join(docs.values()))))
    if len(vocab) > 384:
        raise ValueError('This control is limited to 384 distinct terms')
    def vector(s):
        words = terms(s)
        x = [words.count(t) for t in vocab] + [0]*(384-len(vocab))
        norm = math.sqrt(sum(v*v for v in x))
        return ' '.join(str(v/norm) for v in x) if norm else None
    passages = folder/'passages'
    passages.write_text(''.join(f'{vector(s)}\n{k}.txt | {s}\n' for k,s in docs.items()),encoding='utf8')
    idx = folder/'news.bin'
    subprocess.run([exe,'--mode','index-passages','--input',passages,'--output',idx,'--clusters','4'],check=True)
    q = folder/'q'
    for text,key in ([(question,None)] if question else QUESTIONS):
        print('\n'+text,flush=True)
        v = vector(text)
        if not v:
            print('No terms in common.')
            continue
        q.write_text(v)
        hits = subprocess.check_output([exe,'--mode','query','--index',idx,'--query-file',q,
            '--nprobe','4','--top-k','2','--show-text','1'],encoding='utf8')
        print(hits.strip())
        if key and key+'.txt' not in hits.splitlines()[0]:
            raise SystemExit('Unexpected top-1: '+key)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--chat',action='store_true')
    parser.add_argument('--question')
    parser.add_argument('--exe',type=Path)
    a = parser.parse_args()
    exe = a.exe.resolve() if a.exe else ROOT/('build-ollama' if a.live else 'build')/'rag_ingest'
    if not exe.is_file():
        parser.error('Build first or specify --exe: '+str(exe))
    if a.chat and not a.live:
        parser.error('--chat requires --live')
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if not a.live:
            print('Offline: term counts, C++ IVF-Flat, no neural model',flush=True)
            return offline(folder,exe,a.question)
        cli = [sys.executable,ROOT/'scripts/rag_ollama.py','--exe',exe]
        idx = folder/'demo.bin'
        subprocess.run(cli+['build',NEWS,'--index',idx,'--clusters','4'],check=True)
        subprocess.run([exe,'--mode','inspect','--index',idx],check=True)
        for text in ([a.question] if a.question else [q for q,_ in QUESTIONS]):
            print('\n'+text,flush=True)
            subprocess.run(cli+['ask',text,'--index',idx,'--nprobe','4','--top-k','2']+
                (['--chat-model','gemma3:1b'] if a.chat else []),check=True)
if __name__ == '__main__':
    main()
