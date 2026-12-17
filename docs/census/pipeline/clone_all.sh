#!/bin/zsh
# shallow clone, skip big blobs; public repos only
mkdir -p repos
cat data/targets.txt | xargs -P 8 -I{} zsh -c 'd=repos/${1//\//__}; [ -d $d ] || git clone -q --depth 1 --filter=blob:limit=300k https://github.com/$1.git $d 2>/dev/null || echo FAIL $1' _ {} > data/clone_fail.txt
echo done $(ls repos | wc -l)
