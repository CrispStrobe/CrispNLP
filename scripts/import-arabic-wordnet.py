#!/usr/bin/env python3
"""Convert pinned Arabic WordNet v4.1 WN-LMF; preserve IDs and notices.

This modern, AI-assisted resource is not a reviewed classical dictionary.
Translated examples are deliberately not imported as corpus attestations.
"""
import argparse
import collections
import gzip
import hashlib
import pathlib
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET

REV = '3d244b30a0e4a8807bc7509cac32342ad5a4e86d'
URL = 'https://github.com/Salah-Sal/arabic-wordnet-v4'
SHA = 'bd24bee99026ecc773cf51f3dc58979d8424092a49dc80f90b938fb44d32a085'
POS = {'n': 'noun', 'v': 'verb', 'a': 'adj', 's': 'adj', 'r': 'adv'}
NOTICE_DIR = pathlib.Path(__file__).resolve().parents[1] / 'data/lexicon-notices/arabic-wordnet-v4.1'
NOTICE_SHA = {
    'LICENSE': 'fe1695068028d7c608422e5193b4946216fc74892b20e8f79ed85353225199fc',
    'NOTICE': '4bc7afa9ff87b30383336a1d8963bd845f0be7588c04f37cb1e7d2020cf87fb8',
    'OEWN-LICENSE.md': '5d02a553699c4841d8b33cc5a1313cff1f96264e36e9dc98be829dfc94a6cc73',
    'OEWN-WNDB-License.txt': 'df30ec18fbabcdaf031b79ea026d3e6b959010cffe6dd7be9ac137822175b904',
    'Princeton-WordNet-License.txt': '3cafea2fc6288483d7de5501d00f4e7d6aea5077dafeecdd1bb2fa492ab7f774',
}
CONTROL = re.compile(r'[\x00-\x1f\x7f]')

def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
        return h.hexdigest()

def row(out, *fields):
    if any(CONTROL.search(field) for field in fields):
        raise ValueError(f'control character in {fields[0]}')
    out.write('\t'.join(fields) + '\n')

def convert(src, out):
    if sha(src) != SHA:
        raise ValueError('input digest mismatch; review the new release and its terms first')
    members = collections.defaultdict(list)
    senses, synsets = {}, {}
    examples = 0
    with gzip.open(src, 'rb') as f:
        for event, elem in ET.iterparse(f, events=('start', 'end')):
            if event == 'start' and elem.tag == 'Lexicon':
                if (elem.get('id'), elem.get('language'), elem.get('version'), elem.get('license')) != (
                    'awn4', 'arb', '4.1', 'https://creativecommons.org/licenses/by/4.0/'):
                    raise ValueError('unexpected lexical resource metadata')
            if event != 'end':
                continue
            if elem.tag == 'LexicalEntry':
                lemma = elem.find('Lemma')
                word, pos = lemma.attrib['writtenForm'], POS[lemma.attrib['partOfSpeech']]
                for sense in elem.findall('Sense'):
                    sid, syn = sense.attrib['id'], sense.attrib['synset']
                    if sid in senses:
                        raise ValueError('duplicate sense ID')
                    senses[sid] = (word, pos, elem.attrib['id'], syn)
                    members[syn].append(sid)
                elem.clear()
            elif elem.tag == 'Synset':
                sid = elem.attrib['id']
                if sid in synsets:
                    raise ValueError('duplicate synset ID')
                definitions = [' '.join(''.join(d.itertext()).split()) for d in elem.findall('Definition')]
                relations = [(r.attrib['relType'], r.attrib['target']) for r in elem.findall('SynsetRelation')]
                synsets[sid] = (elem.get('ili', ''), definitions, relations)
                examples += len(elem.findall('Example'))
                elem.clear()
    if set(members) != set(synsets):
        raise ValueError('orphan sense or synset')
    if any(t not in synsets for _, _, rs in synsets.values() for _, t in rs):
        raise ValueError('dangling synset relation')
    if len(senses) != 184238 or len(synsets) != 120630:
        raise ValueError('unexpected resource size')
    anchor = {k: min(v) for k, v in members.items()}
    row(out, 'CRISP-LEXICON', '1')
    row(out, 'source', 'arabic-wordnet-v4.1', 'ar', 'CC-BY-4.0', URL, REV, SHA,
        'Salah Abdo (2026) Arabic WordNet 4.1; Open English WordNet Team (2024); Princeton WordNet 3.0 and 3.1 (Copyright 2006 and 2011 Princeton University, all rights reserved). Converted; AI-assisted definitions unreviewed. Preserve complete companion notices.',
        f'{URL}/blob/{REV}/LICENSE')
    for sid, (word, pos, lexical, syn) in sorted(senses.items()):
        ili, definitions, _ = synsets[syn]
        ref = f'{lexical}/{sid};synset={syn};ili={ili}'
        row(out, 'entry', sid, word, '', pos, '', ref)
        for d in definitions:
            if d:
                row(out, 'definition', sid, 'ar', d, 'unreviewed', ref)
    # Each synset has a deterministic representative sense. Every other member
    # links bidirectionally to it; synset relations connect representatives.
    # They are synset-level evidence, not assertion of a specific lexical root.
    edges = 0
    for syn, (ili, definitions, relations) in sorted(synsets.items()):
        first = anchor[syn]
        ref = f'synset={syn};ili={ili}'
        for sid in sorted(members[syn]):
            if sid != first:
                row(out, 'relation', sid, 'same-synset', first, ref)
                row(out, 'relation', first, 'same-synset', sid, ref)
                edges += 2
        for kind, target in relations:
            row(out, 'relation', first, 'synset:' + kind, anchor[target], ref + ';target=' + target)
            edges += 1
    return len(senses), len(synsets), edges, examples

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=pathlib.Path)
    p.add_argument('output', type=pathlib.Path)
    a = p.parse_args()
    notice_dest = a.output.with_name(a.output.name + '.notices')
    # Refuse to create an unaccompanied output or overwrite an existing notice directory.
    if a.output.exists() or notice_dest.exists():
        raise ValueError('output or notices already exist; choose a fresh path')
    for name, expected in NOTICE_SHA.items():
        source = NOTICE_DIR / name
        if not source.is_file() or sha(source) != expected:
            raise ValueError(f'missing or changed required notice: {name}')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as temp:
        temp = pathlib.Path(temp)
        with (temp / 'pack').open('w', encoding='utf-8', newline='\n') as out:
            stats = convert(a.input, out)
        shutil.copytree(NOTICE_DIR, temp / 'notices')
        (temp / 'notices').replace(notice_dest)
        (temp / 'pack').replace(a.output)
    print(f'{stats[0]} senses, {stats[1]} synsets, {stats[2]} relation records; {stats[3]} synthetic/translated examples withheld; SHA-256 {sha(a.output)}')

if __name__ == '__main__':
    main()
