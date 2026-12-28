#!/usr/bin/env python3
"""Offline integration smoke against pinned Tier A assets; no downloads."""
import argparse
import json
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('exe')
p.add_argument('db')
p.add_argument('pack')
a = p.parse_args()
SHA = 'fc9d9109ddb5430da94def715df05b563cb37ffaec508f3514668ded19438909'

def query(word):
    return json.loads(subprocess.check_output([a.exe, '--db', a.db, SHA, word, a.pack]))

def forms(candidate, category):
    return {f['diac'] for f in candidate['generated'][category]}

def candidate(result, lemma, pos):
    return next(c for c in result['candidates'] if c['lemma'] == lemma and c['pos'] == pos)

r = query('استغفر')
c = candidate(r, 'ٱِسْتَغْفَر', 'verb')
assert 'اِسْتَغْفَرَ' in forms(c, 'past')
assert 'يَسْتَغْفِرُ' in forms(c, 'present')
assert 'اِسْتَغْفِرْ' in forms(c, 'imperative')
family = next(f for f in r['rootFamilies'] if f['root'] == 'غفر')
assert any(rel['targetLemma'] == 'ٱِسْتِغْفَار' for entry in family['matches'] for rel in entry['relations'])
assert len(r['candidates']) > 1, 'ambiguity must not be discarded'
r = query('قال')
c = candidate(r, 'قَال', 'verb')
assert 'قُلْ' in forms(c, 'imperative')
assert 'يَقُولُ' in forms(c, 'present')
r = query('غغغغغغغغغغغغغغغغ')
assert not r['candidates'] and not r['writtenFormMatches'] and not r['rootFamilies']
print('Arabic combined dictionary integration OK')
