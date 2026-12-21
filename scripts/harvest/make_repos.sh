#!/usr/bin/env bash
# Regenerate scripts/harvest/repos.txt: "<language> <owner/repo>" per line, from GitHub search.
# Popular and less popular repos per language (variety, not just the giants), under 30 MB,
# not archived, not forks. Needs `gh auth login`. Run as the owner:
#   bash scripts/harvest/make_repos.sh > scripts/harvest/repos.txt
set -euo pipefail
pick() {  # language, gh language name, stars range, count
  gh search repos --language "$2" --stars "$3" --size "<30000" --archived=false \
    --include-forks false --sort stars --limit "$4" --json fullName -q '.[].fullName' |
    sed "s|^|$1 |"
}
{
  pick python python ">5000" 60;   pick python python "300..5000" 60
  pick js javascript ">5000" 40;   pick js typescript ">5000" 30;  pick js javascript "300..5000" 40
  pick go go ">5000" 30;           pick go go "300..5000" 30
  pick rust rust ">5000" 25;       pick rust rust "300..5000" 25
  pick c c ">5000" 20;             pick c c "300..5000" 20
} | awk '!seen[$2]++' | grep -viE '/(awesome|.*(books|primer|questions|interview|roadmap|cheatsheet|public-apis|guide))'
