#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p inputs
download() {
    local url=$1 file=$2 digest=$3 blob=${4:-}
    if [[ ! -f $file ]]; then
        if ! curl --fail --location --retry 3 "$url" -o "$file.part"; then
            [[ -n $blob ]] || return 1
            echo "Retrying $file from the pinned Git object" >&2
            curl --fail --location --retry 3 -H 'Accept: application/vnd.github.raw+json' \
                "https://api.github.com/repos/$blob" -o "$file.part"
        fi
        printf '%s  %s\n' "$digest" "$file.part" | shasum -a 256 -c -
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "$digest" "$file" | shasum -a 256 -c -
}
he=https://raw.githubusercontent.com/IAHLT/UD_Hebrew-IAHLTKnesset/604cb05eacc95e2fc83a5b7b888815f22953b829
case ${1:-} in
corpora|padt)
    mkdir -p inputs/ud
    while read -r file repo revision sha blob; do
        download "https://raw.githubusercontent.com/$repo/$revision/$file" "inputs/ud/$file" "$sha" "$repo/git/blobs/$blob"
    done < "data/$1.tsv" ;;
quranmorph)
    mkdir -p inputs/ud
    download https://raw.githubusercontent.com/taziksh/quran-frequencies/079cdc74cd494ec1b35011363288d80cae047c51/data/quranmorph/quran-dataset.csv inputs/ud/qm.csv ced8fd50a369ed7524cd551ad36ea278e38bfca5a2886a971ca46be25152dee3 taziksh/quran-frequencies/git/blobs/bb2c88af9eadf44b043759a2235896f69844199e ;;
models)
    while IFS=$'\t' read -r lang url sha; do
        download "$url" "inputs/$lang.gguf" "$sha"
    done < data/models.tsv ;;
he-biblical-clitics)
    model=https://huggingface.co/cstr/CrispNLP-GGUF/resolve/8e6f759c7c38dbd937db371765fded995a007165
    download "$model/hebrew-biblical-clitics/he_v3_biblical-clitics-q8_0.gguf" \
        inputs/he-biblical-clitics.gguf 8b07df28a77f446125eacdaa0c1b7a650b8ed8331c5a956e0365e2066e9ea30b ;;
he-biblical-expanded)
    model=https://huggingface.co/cstr/CrispNLP-GGUF/resolve/81ff1d3c7c0d7964764e12e9c94fc7b253d7240e
    download "$model/hebrew-biblical-expanded/he_v3_biblical-expanded-q8_0.gguf" \
        inputs/he-biblical-expanded.gguf cb07da2893a377c8cb7c91dc1f3b4995e2bd1d71c5b706ced9eebc32e2ef4b67 ;;
he-biblical-library-names)
    model=https://huggingface.co/cstr/CrispNLP-GGUF/resolve/411f3f9bb15480503872024e84037224106a1ba0
    download "$model/hebrew-biblical-library-names/he_v3_biblical-library-names-q8_0.gguf" \
        inputs/he-biblical-library-names.gguf 234ccea5b9310ad0e1586ceaf9eb9a051f216ef88385178b80c37ffab8e56baa ;;
he-biblical-library)
    model=https://huggingface.co/cstr/CrispNLP-GGUF/resolve/e5bacdab0d2fed429e0c82daaf8306572384284b
    download "$model/hebrew-biblical-library/he_v3_biblical-library-q8_0.gguf" \
        inputs/he-biblical-library.gguf 6f9487fd1016bd6200d93e7e9914bcbf1180fa481c4cc3f532155cd34e3ac261 ;;
folio)
    while read -r lang sha; do
        file=inflection-$lang.folio.gz
        download "https://huggingface.co/datasets/cstr/crispfolio-sources/resolve/b19dc9ccff504b28c79f89829f382187a2774fc9/packs/$file" "inputs/$file" "$sha"
        gzip -dc "inputs/$file" > "inputs/$lang.folio"
    done < data/folio.tsv ;;
ner)
    download "$he/he_iahltknesset-ne-ud-train.biose" inputs/he-train.biose 7f5df7a4b732e2e828192444c25f4863cf6847e25f7d83f3f8ca11a11ed546bf IAHLT/UD_Hebrew-IAHLTKnesset/git/blobs/14edfd5765bcb84bc33f36342058dba7328238cf
    download "$he/he_iahltknesset-ne-ud-dev.biose" inputs/he-dev.biose d26da55b6434097b6c51da1837e59bc3c152553da6ceea3633abd8b56fd0d115 IAHLT/UD_Hebrew-IAHLTKnesset/git/blobs/8ae10377199223362f61740270b56825db1955dc
    ar=https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/resolve/f3b43f40dcef6ea30c46aee455ede12f8333601a
    download "$ar/iahlt_ner_train.jsonl" inputs/ar-train.jsonl 20f7df8133499c988bd4703b6574f684198138fc3d0482c0912fd8221f5d65ee
    download "$ar/iahlt_ner_val.jsonl" inputs/ar-dev.jsonl fde6df7118c13d50cb147bb0552ae509a5894e40556dd5cfb2f0c2f9b144e2b0
    fa=https://huggingface.co/datasets/MultiCoNER/multiconer_v2/resolve/4be2d62c912977ee26ed14d2553a4fe17ca3d980/FA-Farsi
    for split in train dev; do
        digest=434dcd0a988a701143aeebc6f61b07953ca67657
        if [[ $split == dev ]]; then digest=967ac4e257d87fb46b5c00c3d23ab56db3fda2a6; fi
        file=inputs/fa-$split.conll
        curl --fail --location --retry 3 "$fa/fa_${split}.conll" -o "$file.part"
        [[ $(git hash-object --no-filters "$file.part") == "$digest" ]] || { echo "Wrong MultiCoNER $split blob" >&2; exit 1; }
        mv "$file.part" "$file"
    done ;;
lemma)
    wiki=https://raw.githubusercontent.com/IAHLT/UD_Hebrew-IAHLTwiki/57af434f22bf88f4e75ccaa43bc1426952ac2fa0
    download "$wiki/he_iahltwiki-ud-train.conllu" inputs/wiki.conllu 6220e928b69f341983ce1d7b27a6f9b5ca62b9d44f8d75697c9b1102c22a0329 IAHLT/UD_Hebrew-IAHLTwiki/git/blobs/079f9806e6c40b699f8ea6eb53d16e91f66ec2f6
    download "$wiki/he_iahltwiki-ud-dev.conllu" inputs/wiki-dev.conllu 851854ff7bcfc5c91c8651e94e32def006de78020b2dcd3934db7259a3a8ba2c IAHLT/UD_Hebrew-IAHLTwiki/git/blobs/a642807769963b27898a882d23138184d7d18068
    download "$he/he_iahltknesset-ud-train.conllu" inputs/parliament.conllu 315be938d0805e1a9d70045fdd82b1e1a90ed8fc70e1639a2ac1d2c72b84c2c2 IAHLT/UD_Hebrew-IAHLTKnesset/git/blobs/84f76e0bd6dd0ba577e79ee662f19acec239558e ;;
training|he-training)
    download "$he/he_iahltknesset-ne-ud-train.conllu" inputs/he-train.conllu bf081634dbefb2eca1cb4ed5e576f8274de923ffaa07b8e15aae33545bfb4f40 IAHLT/UD_Hebrew-IAHLTKnesset/git/blobs/8d4d2ee31d1d969786f6bd98973f644b6d5be643
    download "$he/he_iahltknesset-ne-ud-dev.conllu" inputs/he-dev.conllu f07b403c446f98f229246147fa79255f9f7e66aa3ae8e927e98c4d749104910b IAHLT/UD_Hebrew-IAHLTKnesset/git/blobs/633e1dc20fe52ee9efac9395ee059a4765f590e9
    if [[ $1 == he-training ]]; then exit 0; fi
    download https://raw.githubusercontent.com/Clear-Bible/macula-greek/8423afe47b9e8f24b7772e808af45c7159a6fe7e/SBLGNT/tsv/macula-greek-SBLGNT.tsv inputs/grc.tsv 7f71504fdee8659bdd9f85342e4103d645864c2851b8205915bb298f0c004cc5 Clear-Bible/macula-greek/git/blobs/542e91a27c63319e065a4d9dbb81a969f0ebd38c ;;
*) echo "usage: $0 models|he-biblical-clitics|he-biblical-expanded|he-biblical-library|he-biblical-library-names|training|he-training|folio|ner|lemma|corpora|padt|quranmorph" >&2; exit 1 ;;
esac
