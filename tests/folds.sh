#!/usr/bin/env bash
set -euo pipefail
prepare=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"

cat > first <<'DATA'
# newdoc id = charter-a
# sent_id = a1
1	Roma	Roma	PROPN	_	_	_	_	_	_

# sent_id = a2
1-2	mecum	_	_	_	_	_	_	_	_
1	me	ego	PRON	_	_	_	_	_	_
2	cum	cum	ADP	_	_	_	_	_	_
2.1	erat	sum	AUX	_	_	_	_	_	_

# newdoc id = charter-b
# sent_id = b1
1	MECUM	mecum	X	_	_	_	_	_	_

# sent_id = b2
1	Aurelia	Aurelia	PROPN	_	_	_	_	_	_

DATA
cat > second <<'DATA'
# newdoc id = charter-c
# sent_id = c1
1	Florentia	Florentia	PROPN	_	_	_	_	_	_

# sent_id = c2
1	Italia	Italia	PROPN	_	_	_	_	_	_

DATA
cat first second > fit
"$prepare" folds la fit latin
cmp first latin.0.conllu
cmp second latin.1.conllu
"$prepare" folds la fit latin
cmp first latin.0.conllu
cmp second latin.1.conllu

printf '1\tمُحَمَّد\t_\t_\t_\t_\t_\t_\t_\t_\r\n\r\n' > arabic
printf '1\tزيد\t_\t_\t_\t_\t_\t_\t_\t_\n\n' >> arabic
printf '1\tمحمد\tمحمد\tPROPN\t_\t_\t_\t_\t_\t_' >> arabic
"$prepare" folds ar arabic ar
printf '1\tمُحَمَّد\t_\t_\t_\t_\t_\t_\t_\t_\n\n1\tمحمد\tمحمد\tPROPN\t_\t_\t_\t_\t_\t_\n\n' | cmp - ar.0.conllu
printf '1\tزيد\t_\t_\t_\t_\t_\t_\t_\t_\n\n' | cmp - ar.1.conllu

if "$prepare" folds la first missing; then exit 1; fi
test ! -e missing.0.conllu
test ! -e missing.1.conllu
printf '\n' > empty
if "$prepare" folds la empty missing; then exit 1; fi
cat fit > invalid
printf '1-2\tx\t_\t_\t_\t_\t_\t_\t_\t_\n1\tx\t_\t_\t_\t_\t_\t_\t_\t_\n' >> invalid
if "$prepare" folds la invalid latin; then exit 1; fi
cmp first latin.0.conllu
cmp second latin.1.conllu
printf '1\tbad\trow\n' > invalid
if "$prepare" folds la invalid latin; then exit 1; fi
cp fit collision.0.conllu
if "$prepare" folds la collision.0.conllu collision; then exit 1; fi
cmp fit collision.0.conllu
test ! -e collision.1.conllu

# Consecutive spans in one charter must stay together even without newdoc.
cat > charters <<'DATA'
# reference = document_id='36:1047'-span='1'
1	Roma	Roma	PROPN	_	_	_	_	_	_

# reference = document_id='36:1047'-span='2'
1	Italia	Italia	PROPN	_	_	_	_	_	_

# reference = document_id='84:42'-span='62'
1	Florentia	Florentia	PROPN	_	_	_	_	_	_

DATA
"$prepare" folds la charters llct
test "$(grep -c '36:1047' llct.0.conllu)" = 2
test "$(grep -c '84:42' llct.1.conllu)" = 1
